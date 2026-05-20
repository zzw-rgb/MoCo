# MoCo.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.resnet import resnet50


def build_resnet50_encoder():
    """构建适合 32x32 小图像的 ResNet50 encoder。"""
    modules = []

    # 遍历 ResNet50 的各个子模块，保留卷积特征提取部分。
    for name, module in resnet50().named_children():

        # 原始 ResNet50 的第一层卷积是 kernel_size=7、stride=2，
        # 对 32x32 这类小尺寸图像来说下采样太快。
        # 这里改成 kernel_size=3、stride=1、padding=1，让前期保留更多空间信息。
        if name == "conv1":
            module = nn.Conv2d(
                3,
                64,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            )

        # 去掉最后的 Linear 分类层。
        # 同时去掉 MaxPool2d，避免小图像过早被压缩。
        if not isinstance(module, nn.Linear) and not isinstance(module, nn.MaxPool2d):
            modules.append(module)

    return nn.Sequential(*modules)


class MoCoEncoder(nn.Module):
    """MoCo 使用的基础编码器：ResNet50 encoder + projection head。"""

    def __init__(self, feature_dim=128):
        super(MoCoEncoder, self).__init__()

        # f 是图像编码器，输出 2048 维语义特征。
        self.f = build_resnet50_encoder()

        # g 是投影头 projection head。
        # 对比学习时通常不直接在 2048 维语义特征上计算 loss，
        # 而是先映射到一个更低维的对比学习空间。
        self.g = nn.Sequential(
            nn.Linear(2048, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, feature_dim, bias=True),
        )

    def extract_feature(self, x):
        # 输入图像经过 ResNet50 encoder，得到特征图。
        x = self.f(x)

        # ResNet50 最后会输出 [batch_size, 2048, 1, 1] 形状的特征图，
        # 这里展平成 [batch_size, 2048]，方便接 projection head 或分类器。
        feature = torch.flatten(x, start_dim=1)
        return feature

    def forward(self, x):
        # feature 是 encoder 的原始语义特征，常用于第二阶段分类。
        feature = self.extract_feature(x)

        # out 是 projection head 输出的对比学习特征，常用于第一阶段 MoCo loss。
        out = self.g(feature)

        # 对比学习使用点积/余弦相似度，先做 L2 归一化可以让点积等价于余弦相似度。
        return F.normalize(feature, dim=-1), F.normalize(out, dim=-1)


# 第一阶段：MoCo 无监督对比学习阶段
class MoCoStage1(nn.Module):
    def __init__(self, feature_dim=128, queue_size=4096, momentum=0.999, temperature=0.07):
        super(MoCoStage1, self).__init__()

        if queue_size <= 0:
            raise ValueError("queue_size 必须大于 0。")

        # encoder_q 是 query encoder，会被反向传播和优化器直接更新。
        self.encoder_q = MoCoEncoder(feature_dim=feature_dim)

        # encoder_k 是 key encoder，不直接反向传播，而是由 encoder_q 动量更新得到。
        # 这样 key 表示变化更平滑，队列里的负样本特征不会因为模型快速变化而失效得太快。
        self.encoder_k = MoCoEncoder(feature_dim=feature_dim)

        self.feature_dim = feature_dim
        self.queue_size = queue_size
        self.momentum = momentum
        self.temperature = temperature

        # 初始化 key encoder：先完全复制 query encoder 的参数。
        # 后续训练中，key encoder 只通过动量更新，不接收梯度。
        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_k.data.copy_(param_q.data)
            param_k.requires_grad = False

        # queue 保存历史 batch 的 key 特征，作为当前 query 的负样本。
        # shape: [feature_dim, queue_size]，这样 q @ queue 可以直接得到 [B, queue_size]。
        self.register_buffer("queue", torch.randn(feature_dim, queue_size))
        self.queue = F.normalize(self.queue, dim=0)

        # queue_ptr 指向下一次写入队列的位置。
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def _momentum_update_key_encoder(self):
        """用 query encoder 的参数动量更新 key encoder。"""
        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_k.data = param_k.data * self.momentum + param_q.data * (1.0 - self.momentum)

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys):
        """将当前 batch 的 key 放入队列，并挤出最旧的负样本。"""
        keys = keys.detach()
        batch_size = keys.shape[0]

        # 如果 batch 比队列还大，只保留最后 queue_size 个 key。
        # 正常训练建议 queue_size 远大于 batch_size。
        if batch_size >= self.queue_size:
            self.queue.copy_(keys[-self.queue_size:].t())
            self.queue_ptr[0] = 0
            return

        ptr = int(self.queue_ptr.item())
        end = ptr + batch_size

        if end <= self.queue_size:
            self.queue[:, ptr:end] = keys.t()
        else:
            # 写到队列尾部后，从队列头部继续环形写入。
            first_part = self.queue_size - ptr
            self.queue[:, ptr:] = keys[:first_part].t()
            self.queue[:, :end - self.queue_size] = keys[first_part:].t()

        self.queue_ptr[0] = end % self.queue_size

    def forward(self, im_q, im_k):
        """
        im_q: query 视图，同一张图片的第一种随机增强。
        im_k: key 视图，同一张图片的第二种随机增强。

        MoCo 的标签固定为 0：
        logits 的第 0 列是正样本 q·k，后面的列是 q 与队列中负样本的相似度。
        """

        # query encoder 正常前向传播，q 会参与反向传播。
        _, q = self.encoder_q(im_q)

        with torch.no_grad():
            # key encoder 先动量更新，再产生当前 batch 的 key。
            self._momentum_update_key_encoder()
            _, k = self.encoder_k(im_k)

        # 正样本相似度：每个 q 只和同一张图片的 k 构成正样本对。
        # shape: [batch_size, 1]
        l_pos = torch.einsum("nc,nc->n", [q, k]).unsqueeze(-1)

        # 负样本相似度：每个 q 和队列里的所有历史 key 对比。
        # shape: [batch_size, queue_size]
        l_neg = torch.einsum("nc,ck->nk", [q, self.queue.clone().detach()])

        # 第 0 列是正样本，其余列是负样本。
        logits = torch.cat([l_pos, l_neg], dim=1)
        logits /= self.temperature

        # CrossEntropyLoss 中 label=0 表示每一行都把第 0 列当成正确类别。
        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)

        # 当前 batch 的 key 在计算完本轮 loss 后入队，供后续 batch 作为负样本。
        self._dequeue_and_enqueue(k)

        return logits, labels, q, k


# 第二阶段：有监督分类学习阶段
class MoCoStage2(nn.Module):
    def __init__(self, num_class, feature_dim=128, freeze_encoder=True):
        super(MoCoStage2, self).__init__()

        # 为了能够直接加载第一阶段权重，这里保留 encoder_q 这个名字。
        # 第一阶段保存的 state_dict 里有 encoder_q.f.* 和 encoder_q.g.*，
        # 第二阶段 strict=False 加载时会自动复用 encoder_q 的权重，忽略 encoder_k 和 queue。
        self.encoder_q = MoCoEncoder(feature_dim=feature_dim)

        # 分类器：把 encoder 输出的 2048 维语义特征映射到类别数 num_class。
        self.fc = nn.Linear(2048, num_class, bias=True)
        self.freeze_encoder = freeze_encoder

        if self.freeze_encoder:
            # 线性评估阶段只训练最后的分类器 fc。
            for param in self.encoder_q.parameters():
                param.requires_grad = False

    def train(self, mode=True):
        super(MoCoStage2, self).train(mode)

        # 冻结 encoder 时，让 BatchNorm 保持 eval 状态，避免训练分类器时改动 encoder 统计量。
        if self.freeze_encoder:
            self.encoder_q.eval()
        return self

    def forward(self, x):
        # 第二阶段使用 encoder 的原始语义特征，不使用 projection head 的低维对比特征。
        feature = self.encoder_q.extract_feature(x)
        out = self.fc(feature)
        return out


if __name__ == "__main__":
    # 打印 ResNet50 的各个子模块名称和结构，便于学习 encoder 是如何被拆出来的。
    for name, module in resnet50().named_children():
        print(name, module)
