# Fusion Function Implemented by the Tool<a name="ZH-CN_TOPIC_0000002548668643"></a>

<!-- md-trans-meta sourceCommit=3c3a5e8502671f783f49469aeb20515514259d3e translatedAt=2026-12-08T02:58:46.989Z pushedAt=2026-12-21T10:26:27.360Z nl=2 -->

## Fusion Function<a name="section0331458296"></a>

Currently, the tool mainly implements Conv+BN fusion. Before quantization, AMCT performs Conv+BN fusion on the "**torch.nn.Conv2d**+**torch.nn.BatchNorm2d**" structure in the model, and the fused **torch.nn.BatchNorm2d** layer is deleted.
