# 本地交付包

当前版本位于 `joint/Wukong-V3-R11.zip`，包含两个任务、6 份模型和官方运行框架。参见[还原步骤与验收](../submission/joint/README.md)。以下为历史覆盖包。

| 位置 | 用途 |
| --- | --- |
| `悟空战队-决赛镜像构建包-V3-R11.zip` | 队长构建包（与 `悟空.zip` 相同）：`participant/` 双任务工程、`orin-nx/` 板端系统、新版方案 Word/PDF 及校验工具，由 `tools/build_captain.py` 生成 |
| `final/` | [网带复核最终版](https://huggingface.co/Vociepeak/ChinaMobile_pingpong/resolve/main/releases/final_stage/%E4%B9%92%E4%B9%93%E7%90%83%E5%86%B3%E8%B5%9B%E6%9C%80%E7%BB%88%E7%89%88-%E7%BD%91%E5%B8%A6%E5%A4%8D%E6%A0%B8.zip) |
| `previous/` | 本地 V5、V6 历史候选 |

ZIP 由 Git 忽略，克隆后可按需下载。核对 [SHA-256 清单](../submission/manifest.json) 后按[交付说明](../submission/README.md)使用。远端模型仓库仍使用 `releases/final_stage/`。
