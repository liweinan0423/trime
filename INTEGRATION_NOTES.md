# LM 候选重排接入说明

## 改动点

- `app/src/main/java/com/osfans/trime/ime/lm/LmReranker.kt`（新增）
  - ONNX Runtime Android 1.32.0 懒加载 `assets/ime-lm/ime-lm-w8.onnx` + `vocab.json`，
    加载在 IO 协程，失败静默禁用。
  - `rerank(context, candidates)`：取前 9 个候选，batch=候选数，
    序列=上文尾部 64 字+候选，右填充到等长（pad 在候选之后，
    因果注意力看不到，RoPE 位置精确）。分数=候选每个字的平均 logprob，
    只算候选字。返回 display->original 下标顺序，失败返回 null。
  - 开关：`LmReranker.ENABLED`（默认 true）。
- `app/src/main/java/com/osfans/trime/core/Rime.kt`
  - `emitResponse()` 发送候选前重排前 9 个，修正 highlighted，
    label 按显示位置重排（数字键与显示一致）。
  - 保存 display->original 映射；`selectCandidate`/`deleteCandidate`
    把显示下标映射回原始下标。`getCandidates(0, ...)` 同步置换头部，
    使展开列表与候选栏一致（global 下标语义统一为显示顺序）。
  - 空格（keysym 0x20）/数字键 1-9（0x31-0x39）在 `processKeyInner`
    拦截：仅当重排改变了顺序、无修饰键、且（空格时）高亮在第一名，
    改为 `selectRimeCandidate(原始下标, false)`，不把按键传给 librime。
  - context 来源：`emitResponse` 里累积最近提交文本（上限 128 字）。
    librime 不提供已提交上文，这是近似。
- `gradle/libs.versions.toml` + `app/build.gradle.kts`
  - 新增 `onnxruntime-android` 1.32.0（支持 MatMulNBits 量化算子）。
  - `applicationId` 改为 `com.osfans.trime.imelm`（debug 再加 `.debug` 后缀），
    可与原版共存；namespace 不变，manifest 的 provider authorities 用
    `${applicationId}` 占位，自动跟随。
- 应用名：`Trime·小模型` / `同文·小模型`（values、values-zh-rCN、values-zh-rTW）。
- `.github/workflows/build-apk-release.yml`（新增）
  - push tag `v*` 或 workflow_dispatch 触发；temurin 25 + Android SDK +
    按 Makefile 的 cmake-version 装 CMake；submodules recursive。
  - 从私有仓库 `liweinan0423/ime-lm-zh` Release v1.0 下载模型到
    `app/src/main/assets/ime-lm/ime-lm-w8.onnx`。
  - `BUILD_ABI=arm64-v8a make debug`，APK 改名 `trime-ime-lm-<tag>.apk`
    上传到本仓库 Release；workflow_dispatch 时 tag 自动生成 `v0.1.0-<run_number>`。

## CI 需要的 secret

- `MODEL_REPO_TOKEN`：能读 `liweinan0423/ime-lm-zh` 私有仓库 Release 的
  GitHub token（fine-grained PAT，对该仓库 Contents: Read 即可），
  在本仓库 Settings -> Secrets and variables -> Actions 添加。
- 上传本仓库 Release 用内置 `GITHUB_TOKEN`（workflow 已声明 contents: write）。

## 已知限制

- 延迟：推理同步跑在 rime dispatcher 线程（不在 UI 线程），
  batch=9、序列约 70 时手机 CPU 预计几十毫秒量级，每次按键都跑。
  后续优化方向：KV cache 增量打分（上文只算一次）、只在候选变化时重排、
  异步重排+防闪烁。模型未加载完成前不重排，不阻塞输入。
- context 只是最近提交文本的累积：退格删除、切换应用/输入框、光标移动
  都不会修正它；组合中已选的词（commitTextPreview）未纳入。
  上文为空时不重排（保留 librime 原序）。
- 空格拦截仅当高亮在显示第一名；用户用方向键移动高亮后空格走 librime
  原逻辑（选 librime 内部高亮，可能与显示高亮不一致）。
- 数字键拦截要求当前有候选且数字在候选数内；方案本身用数字选词以外
  的数字输入场景（如九宫格）需真机验证。
- 翻页后映射对应当前页；展开列表（global）与候选栏靠 getCandidates
  头部置换保持一致，分页大小 48 > 9 时成立。
- 候选含词表外字/emoji 时按 <unk> 计分，可能低估。
- debug APK 用 debug 签名，可直接安装；与原版 Trime 共存需在系统设置里
  单独启用「同文·小模型」。
