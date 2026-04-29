import torch
import torch.nn as nn
from Model.common.swin_transformerV2 import SwinTransformerV2
from thop import profile, clever_format

class DyT(nn.Module):
    def __init__(self, num_features, alpha_init_value=0.5):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1) * alpha_init_value)
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        x = torch.tanh(self.alpha * x)
        return x * self.weight + self.bias

class CBAM(nn.Module):
    def __init__(self, channel, reduction=16, spatial_kernel=7):
        super(CBAM, self).__init__()

        # channel attention 压缩H,W为1
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)

        # shared MLP
        self.mlp = nn.Sequential(
            # Conv2d比Linear方便操作
            # nn.Linear(channel, channel // reduction, bias=False)
            nn.Conv2d(channel, channel // reduction, 1, bias=False),
            # inplace=True直接替换，节省内存
            nn.ReLU(inplace=True),
            # nn.Linear(channel // reduction, channel,bias=False)
            nn.Conv2d(channel // reduction, channel, 1, bias=False)
        )

        # spatial attention
        self.conv = nn.Conv2d(2, 1, kernel_size=spatial_kernel,
                              padding=spatial_kernel // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        max_out = self.mlp(self.max_pool(x))
        avg_out = self.mlp(self.avg_pool(x))
        channel_out = self.sigmoid(max_out + avg_out)
        x = channel_out * x

        max_out, _ = torch.max(x, dim=1, keepdim=True)
        avg_out = torch.mean(x, dim=1, keepdim=True)
        spatial_out = self.sigmoid(self.conv(torch.cat([max_out, avg_out], dim=1)))
        x = spatial_out * x
        return x


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return x + self.conv(x)


"Group Convolution Weight Smooth Adjustment Module"
"alpha阈值系数 steepness过渡陡度 factor增强因子"
class GCSA(nn.Module):
    def __init__(self, in_ch, out_ch, group, alpha, steepness, factor):
        super(GCSA, self).__init__()
        self.group = group
        self.sigmoid = nn.Sigmoid()
        self.sub_channels = out_ch // group
        self.relu = nn.LeakyReLU(0.2, inplace=True)

        # 为4个分组定义不同尺寸的卷积核
        self.conv_kernels = nn.ModuleList([
            nn.Conv2d(self.sub_channels, self.sub_channels, kernel_size=1, stride=1, padding=0),
            nn.Conv2d(self.sub_channels, self.sub_channels, kernel_size=3, stride=1, padding=1),
            nn.Conv2d(self.sub_channels, self.sub_channels, kernel_size=5, stride=1, padding=2),
            nn.Conv2d(self.sub_channels, self.sub_channels, kernel_size=7, stride=1, padding=3)
        ])

        self.cbam = CBAM(self.sub_channels)
        # # 为每个通道学习独立的增强参数
        self.alpha = nn.Parameter(torch.ones(1, self.sub_channels, 1, 1) * alpha)
        self.steepness = nn.Parameter(torch.ones(1, self.sub_channels, 1, 1) * steepness)
        self.factor = nn.Parameter(torch.ones(1, self.sub_channels, 1, 1) * factor)

        self.conv = nn.Conv2d(in_channels=in_ch, out_channels=out_ch, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        split = []
        mask = []
        for i in range(self.group):
            temp = x[:, self.sub_channels * i:self.sub_channels * (i + 1), :, :]

            # 对每个分组应用不同尺寸的卷积核
            if i < len(self.conv_kernels):
                temp = self.conv_kernels[i](temp)
                temp = self.relu(temp)

            split.append(temp)

        for y in split:
            y_mask = self.cbam(y)
            y_mask = torch.sigmoid(y_mask)

            # 计算均值作为基准
            mean = torch.mean(y_mask, [1, 2, 3], keepdim=True)

            # 计算标准差，用于自适应阈值
            std = torch.std(y_mask, [1, 2, 3], keepdim=True)

            # 自适应阈值 = 均值 + α*标准差
            threshold = mean + self.alpha * std

            # 软增强：高于阈值的区域进行平滑放大
            enhance_mask = torch.sigmoid((y_mask - threshold) * self.steepness)  # 平滑过渡
            enhanced_y = y_mask * (1 + enhance_mask * (self.factor - 1))

            # 限制最大值不超过1
            enhanced_y = torch.clamp(enhanced_y, 0, 1)
            enhanced_y = y * enhanced_y
            mask.append(enhanced_y)

        mask = torch.cat(mask, dim=1)
        x_0 = self.conv(mask)
        return x + x_0


"DHUM/THUM"
class UP(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(UP, self).__init__()
        # swin1上采样路径 (4倍上采样)
        self.swin1_upsample = nn.Sequential(
            # 第一次2倍上采样
            nn.Conv2d(in_channels, in_channels * 4, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels * 4),
            nn.ReLU(inplace=True),
            nn.PixelShuffle(upscale_factor=2),  # 输出通道: in_channels
            nn.Conv2d(in_channels, in_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),

            # 第二次2倍上采样
            nn.Conv2d(in_channels, in_channels * 4, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels * 4),
            nn.ReLU(inplace=True),
            nn.PixelShuffle(upscale_factor=2),  # 输出通道: in_channels
            nn.Conv2d(in_channels, out_channels, 3, padding=1)
        )

        # swin2上采样路径 (8倍上采样)
        self.swin2_upsample = nn.Sequential(
            # 第一次2倍上采样
            nn.Conv2d(in_channels * 2, (in_channels * 2) * 4, 3, padding=1, bias=False),
            nn.BatchNorm2d((in_channels * 2) * 4),
            nn.ReLU(inplace=True),
            nn.PixelShuffle(upscale_factor=2),  # 输出通道: in_channels*2
            nn.Conv2d(in_channels * 2, in_channels * 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels * 2),
            nn.ReLU(inplace=True),

            # 第二次2倍上采样
            nn.Conv2d(in_channels * 2, (in_channels * 2) * 4, 3, padding=1, bias=False),
            nn.BatchNorm2d((in_channels * 2) * 4),
            nn.ReLU(inplace=True),
            nn.PixelShuffle(upscale_factor=2),  # 输出通道: in_channels*2
            nn.Conv2d(in_channels * 2, in_channels * 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels * 2),
            nn.ReLU(inplace=True),

            # 第三次2倍上采样
            nn.Conv2d(in_channels * 2, (in_channels * 2) * 4, 3, padding=1, bias=False),
            nn.BatchNorm2d((in_channels * 2) * 4),
            nn.ReLU(inplace=True),
            nn.PixelShuffle(upscale_factor=2),  # 输出通道: in_channels*2
            nn.Conv2d(in_channels * 2, out_channels * 2, 3, padding=1)
        )

    def forward(self, swin1, swin2):
        out1 = self.swin1_upsample(swin1)  # 4倍上采样 [B, out_channels, 4*H, 4*W]
        out2 = self.swin2_upsample(swin2)  # 8倍上采样 [B, out_channels*2, 8*H, 8*W]
        return out1, out2

class Net(nn.Module):
    def __init__(self, ms_channel, pan_channel=1):
        super(Net, self).__init__()
        if ms_channel == 8:
            alpha = 0.2
            steepness = 6
            factor = 1.5
        else:
            alpha = 0.8
            steepness = 10
            factor = 2.0
        self.relu = nn.ReLU(inplace=True)
        channel = ms_channel + pan_channel
        self.channel = channel

        self.conv_first = nn.Conv2d(in_channels=channel , out_channels=channel*4, kernel_size=(3, 3),
                                       stride=(1, 1), padding=1)

        self.conv_second = nn.Conv2d(in_channels=channel*4, out_channels=channel*16, kernel_size=(7, 7),
                                       stride=(1, 1), padding=3)

        self.FE1 = GCSA(in_ch=channel*16, out_ch=channel*16, group=4, alpha=alpha, steepness=steepness, factor=factor)

        self.conv_third = nn.Conv2d(in_channels=channel*32, out_channels=channel*32, kernel_size=(3, 3),
                                       stride=(1, 1), padding=1)

        self.FE2 = GCSA(in_ch=channel*32, out_ch=channel*32, group=4, alpha=alpha, steepness=steepness, factor=factor)

        self.swin = SwinTransformerV2(in_chans=channel*4, embed_dim=channel*4*4, depths=[2, 2],
                                         num_heads=[4, 8], window_size=4, norm_layer=DyT)

        #self.conv_down = nn.Conv2d(in_channels=channel * 64, out_channels=channel * 64, kernel_size=(3, 3),
         #                              stride=(1, 1), padding=1)

        self.up = UP(channel*16, channel*16)

        self.fusion_model = nn.Sequential(
            nn.Conv2d(in_channels=64 * channel,
                      out_channels=256, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(256),
            self.relu,

            ResidualBlock(256),

            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            self.relu,

            ResidualBlock(128),

            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            self.relu,

            ResidualBlock(64),

            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            self.relu,

            nn.Conv2d(32, ms_channel, kernel_size=3, padding=1),
            nn.Tanh()
        )


    def forward(self, ms, pan):
        x = torch.cat([ms, pan], dim=1)
        x = self.conv_first(x)
        swin_first, swin_second = self.swin(x)
        swin_first, swin_second = self.up(swin_first, swin_second)
        input = self.conv_second(x)
        fe_first = self.FE1(input)
        fe_first = torch.cat([fe_first, swin_first], dim=1)
        fe_first = self.conv_third(fe_first)
        fe_second = self.FE2(fe_first)
        input = torch.cat([fe_second, swin_second], dim=1)

        output = self.fusion_model(input)

        return output + ms


if __name__ == "__main__":
    model = Net(4).cuda()
    ms = torch.rand(1, 4, 256, 256).cuda()
    pan = torch.rand(1, 1, 256, 256).cuda()
    y = model(ms, pan)
    print(y.shape)

    print("===> Parameter numbers : %.3fM" % (sum(p.numel() for p in model.parameters()) / 1000000.0))
    flops, params = profile(model, inputs=(ms, pan))
    flops, params = clever_format([flops, params], "%.3f")
    print(flops, params)

