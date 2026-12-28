# 第三方素材与署名

## Ender 方舟查牌站素材

来源：[Next-Ark-Nova-Cards](https://github.com/Ender-Wiggin2019/Next-Ark-Nova-Cards)，作者与维护者 Ender-Wiggin2019，前身参考 Simeon Simeonov 的卡牌站。固定版本 `6f67a11b9a038d75bb327cd1abfe20165d6c0055`。

引入 297 个卡面素材文件，逐文件原路径、Git blob 校验值及 SHA-256 记录于 `third-party/ender/asset-manifest.json`。图片原字节保留；运行时按卡号选取、裁切图集、缩放，并叠加现有中文摘要与实时数值。没有导入上游的 BGA 页面逻辑、私有源码或账号服务。默认自绘；用户可在顶栏选择参考站卡面。素材随本程序本地提供，游玩时不请求上游网站。

2026-10-12另整理109个文件，涵盖地图、组件、奖励、字体、中英文描述和只读数据参考。清单见 `third-party/ender/material-manifest.json`，保留原字节的文件位于 `web/static/reference-materials/`。本项目生成的 `catalog.html`、`catalog.json`、`descriptions.zh-CN.json`与上游文件分开记录，不冒充上游原作。语言规范化差异见 `description-normalization.json`；没有根据上游说明重新定义结算规则。

字体原始name表署名保存在 `third-party/ender/font-notices.json`：Myriad Pro包含Adobe Systems Incorporated的版权及许可网址；Espera已解析记录中未发现版权/许可字段；Inter WOFF2尚未解析name表，其字段明确记为未知。未发现字段不等于无版权或无许可限制。本项目按已确认的复用范围保存和使用，未给字体添加任何新的开放许可证。参考站卡面使用Myriad Pro拉丁字符和Espera数字；其他字体供素材库预览。上游图集CSS只作为坐标资料保存，不在应用内执行。

## 旧版卡牌站配色

来源：[ark-nova-cards](https://github.com/Ender-Wiggin2019/ark-nova-cards/tree/3cc29a59ecaaf031fa91c99e2916895e5b59028c)，`css/mystyles-ark.css` 的四条类别渐变。Copyright (c) 2019, Simeon Simeonov. Contributors include Ender. BSD-3-Clause。完整许可保留在 `third-party/ark-nova-cards/LICENSE.txt`；改为 CSS 变量，只用于参考站样式。

## 海洋世界保护项目插图

海洋世界 133–139 的参考图片来自 [Ludex 卡牌和组件页](https://ludex.dev/ark-nova/cards/)。用户于 2026-11-10 确认本项目获准接入这些插图。原始文件和 SHA-256 记录于 `third-party/marine-project-art.json`。界面取卡图上方的插图区域，卡名、条件和结算继续使用本项目规则数据。

## 双语完整版卡面图片包（`web-wasm/static/card-images/`）

Web UI 的可选「新版图片 / Card Art」模式内置了一套完整的双语（`zh-CN` / `en-US`）WebP 整卡卡面与行动卡图片包（共 707 张：全部 299 张卡牌的中英文版本 + 海洋世界版本覆盖 + 50×2 张行动卡），同时完整保留「原版样式 / Classic」与「自绘 / Vector」切换选项（图片缺失时自动回退原版样式）。

- 英文整卡与行动卡图片、以及海洋世界保护项目 133–139 原图源自开源社区项目 [Next-Ark-Nova-Cards](https://github.com/Ender-Wiggin2019/Next-Ark-Nova-Cards) 与 [ark-nova-replay-analysis](https://github.com/th1rt3en/ark-nova-replay-analysis)（仅作本地静态资源提供，游玩时不请求上游站点）。
- 海洋世界保护项目 133–139 的中文版卡面与推广卡 561（水豚 / Capybara）映射由本项目基于上述开源英文卡面与官方中译名本地排版补全；全部卡牌结算规则仍严格以本项目规则引擎数据为准。
- 《方舟动物园》原版美术与游戏版权归 Feuerland Spiele / Capstone Games 及各语言出版方所有；本图片包仅用于开源学习、规则研究与个人离线复盘，未对其附加任何新的开放素材许可。
