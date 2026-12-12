# MapTRv2 Git 上传与双端协作避坑手册

> 适用环境：Windows 11 + Git for Windows 2.55.0.windows.3；WSL2 `UniAD`（Ubuntu 22.04.5 LTS，git 2.34.1）。
> 目标仓库：`https://github.com/WayneCherish/VisionModel.git`（public，默认分支 `main`）。
> 本文记录 2026-12-12 真实上传过程、故障现象-根因-处置，以及 **WSL 专项注意事项**。
> 所有命令均使用绝对路径；PAT 一律用 `<YOUR_PAT>` 占位，不写入任何文件。

---

## 0. 先记住这四条结论

1. **优先 WSL，Windows 侧代理时通时断**：本机 Windows 侧经动态本地代理访问 `github.com`，早前反复 `502`/超时，数小时后 `git ls-remote` 与 `git push` 又恢复正常（代理端口也由 `61533` 变为 `63927`）。WSL 侧无代理环境变量，全程稳定 200。所以：能走 WSL 就走 WSL；Windows 侧失败时先按 §5.3 诊断，不要急着改架构。
2. **PAT 与 git credential manager 是两套认证**：本次 PAT 只用于 GitHub REST API；Windows 的 `credential.helper=manager` 里没有对应凭据，所以 `git push` 报 `Invalid username or token` 属于正常现象，不是 token 失效。
3. **空仓库不能直接建 blob**：GitHub REST Git Data API 对空仓库返回 `409 Git Repository is empty.`。必须先用 Contents API 提交一个文件建立初始提交，之后再批量上传。
4. **API 上传后必须对齐本地历史**：API 造出的提交与本地 `git commit` 的 SHA 不同（即使文件逐字节一致）。不对齐会导致以后 `git push` 被 `non-fast-forward` 拒绝。本次已用 `git fetch origin && git reset --mixed origin/main` 修正。

---

## 1. 环境矩阵（两实测对照）

| 项目 | Windows（Git Bash） | WSL `UniAD` |
|---|---|---|
| 系统 | Windows 11 | Ubuntu 22.04.5 LTS |
| git | 2.55.0.windows.3 | 2.34.1 |
| 全局身份 | `WayneCherish / liuwei36@outlook.com` | **未配置**（`git config --global --list` 为空） |
| 代理 | `http_proxy=http://127.0.0.1:63927`（**端口动态**，早前为 `61533`） | **无代理环境变量** |
| `NO_PROXY` | `127.0.0.1,localhost,::1` | 无 |
| TLS 后端 | 已改为 `openssl`（原 SChannel 报错） | 系统 OpenSSL |
| credential helper | `manager`（来自 PortableGit 的 `etc/gitconfig`） | 无 |
| gh CLI | 未安装 | 未安装 |
| SSH key | 只有 `Host beiqi`（10.50.0.88） | 只有 `known_hosts`，**无私钥** |
| `core.autocrlf` | 仓库级 `false` | `false` |
| `core.filemode` | — | `false`（`/mnt/c` 挂载，见 §4.3） |
| `github.com` | 经代理 `502`/超时（曾） | HTTP 200 |
| `api.github.com` | 可达 | HTTP 200 |
| `git ls-remote` | 本次恢复后成功 | 成功，返回 `4efa054...HEAD` |

> 代理端口会随 WorkBuddy 会话变化：**永远用 `env | grep -i proxy` 现查，不要把 `63927`/`61533` 写死进脚本或文档。**

---

## 2. 本次完整上传流程（可复用）

### 阶段 0｜敏感信息与大文件处理（**推送前必做**）

1. 手册中的 nuScenes 账号密码替换为占位符：

   ```text
   > - **邮箱（用户名）**：`<NUSC_USER>`
   > - **密码**：`<NUSC_PASSWORD>`
   ```

2. 真实凭据落到本地被忽略文件：

   ```text
   C:/Users/Alienware/WorkBuddy/2026-12-06-08-11-30/.local_nuscenes_credentials.md
   ```

3. `.gitignore` 排除项：

   ```gitignore
   ckpts/                 # 463 MB 权重
   data/
   inputs/
   outputs/
   *.pth
   *.pkl
   *.mp4
   *.onnx
   *.engine
   .workbuddy/
   __pycache__/
   *.pyc
   .local_nuscenes_credentials.md
   ```

4. 新增 `README.md`（环境、资产获取、快速复现、凭据边界、D-01 已知问题）。

5. **预扫描**，确认暂存区无明文：

   ```bash
   git grep -n -I -E 'liuwei36@outlook|密码.*`|<NUSC_PASSWORD>' -- . || echo CLEAN
   ```

### 阶段 1｜本地初始化与提交

```bash
cd /c/Users/Alienware/WorkBuddy/2026-12-06-08-11-30
git init
git config core.autocrlf false     # 关键：保持 67 个 .sh 全 LF
git branch -m main
git add -A
git commit -m "feat: MapTRv2 复现、AR 可视化与部署文档/脚本入库（凭据脱敏）"
git ls-files | wc -l               # 111
```

> **WSL 里若从 `/mnt/c/...` 操作同一个仓库**，不要重复 `git init`；直接 `cd /mnt/c/Users/Alienware/WorkBuddy/2026-12-06-08-11-30` 即可，见 §4。

### 阶段 2｜远端诊断（先确认再传）

```bash
# 仓库是否存在、是否为空
curl -sS -m 20 -H "Authorization: Bearer $GH_PAT" \
  -H 'Accept: application/vnd.github+json' \
  https://api.github.com/repos/WayneCherish/VisionModel

# 分支 ref：空仓库返回 409 "Git Repository is empty."
curl -sS -m 20 -H "Authorization: Bearer $GH_PAT" \
  https://api.github.com/repos/WayneCherish/VisionModel/git/ref/heads/main

# Git 协议连通性（不需要 token，public 仓库即可）
git ls-remote https://github.com/WayneCherish/VisionModel.git HEAD
```

本次诊断结论：仓库空、`main` 不存在、API 可达、Windows 侧 `git push` 因代理失败。

### 阶段 3｜上传（API 兜底路径）

> 若 WSL `git push` 可用，直接用 §5.1；以下是本次实际成功的 API 路径。

**Step A — bootstrap（绕过 409）**：用 Contents API 提交 `README.md`，产生初始提交 `055ea08` 与 `main` ref。

```python
PUT /repos/WayneCherish/VisionModel/contents/README.md
{
  "message": "chore: bootstrap repository",
  "content": "<base64 of README.md>",
  "branch": "main"
}
```

**Step B — 批量建 blob + tree + commit**：

```python
# 1) 对每个文件 POST /git/blobs {"content": base64, "encoding": "base64"}
#    用 8 线程并发，110 个文件
# 2) GET /git/ref/heads/main → parent_sha → GET /git/commits/<sha> → base_tree
# 3) POST /git/trees {"base_tree": base_tree, "tree": [{path, mode:"100644", type:"blob", sha}]}
# 4) POST /git/commits {"message": "...", "tree": tree_sha, "parents": [parent_sha]}
# 5) PATCH /git/refs/heads/main {"sha": commit_sha, "force": false}
```

本次产出：`TREE_SHA 40a4203...`、`COMMIT_SHA 4efa0540704325fc6fe53c2e1d194ac15bcf0b1b`。

**Step C — 逐项校验**（不要只看"上传成功"）：

```python
remote = {e["path"]: e["sha"] for e in api("GET", "/git/trees/<tree_sha>?recursive=1")["tree"]
          if e["type"] == "blob"}
# 本地：git -c core.quotepath=false ls-tree -r HEAD
# 注意 core.quotepath=false，否则中文路径被转义成 "\345\217\257..." 造成假阳性
assert set(local) == set(remote) and all(local[p] == remote[p] for p in local)
```

本次结果：`local_files: 111`、`remote_files: 111`、`sha_mismatch_count: 0`、`EXACT_MATCH: True`。

### 阶段 4｜对齐本地与远端历史（**最容易漏**）

API 提交的 SHA 与本地 `git commit` 不同，必须对齐：

```bash
git fetch origin
git reset --mixed origin/main    # 工作树不动；内容已校验一致
git status --short --branch      # ## main，干净
git log --oneline -3
# 4efa054 feat: ...
# 055ea08 chore: bootstrap repository
```

> 用 `--mixed`（默认）而非 `--hard`：工作树文件不被覆盖，万一有本地差异还能看见。
> 本地原提交 `b6bc058` 仍在 reflog 里可找回。

---

## 3. 故障 → 根因 → 处置速查

| 现象 | 根因 | 处置 |
|---|---|---|
| `fatal: unable to access 'https://github.com/...': error:100003 ... missing close_notify` | Windows Git 默认 SChannel TLS 实现与代理不兼容 | `git config --global http.sslBackend openssl` |
| 切 OpenSSL 后仍失败，`curl -I github.com` 返回 `502` | 本机本地代理 `127.0.0.1:<动态端口>` 对 `github.com` 的 CONNECT 失败（早前端口 `61533`，本次 `63927`） | ① 改用 WSL 直连；② 或走 `api.github.com`（经代理可达）；③ 或 `--noproxy '*'` 直连 |
| `POST /git/blobs` 返回 `409 Git Repository is empty.` | GitHub 不允许空仓库直接写 Git Data API | 先 Contents API PUT 一个文件（见 §3 Step A） |
| `git push` 报 `Invalid username or token. Password authentication is not supported` | PAT 只给了 REST API，`credential.helper=manager` 里没有 git 凭据 | WSL 侧配置凭据，或用一次性 token URL（§5.1）；**不要**把 PAT 写进 `.git/config` |
| 推送大包（>10 MB / 数百文件）报 `OpenSSL SSL_read: unexpected eof`（Win）或 `GnuTLS recv error (-110)`（WSL） | 代理/网络对大 payload 的 TLS 连接提前断开；小提交正常、大提交必失败 | 回退 REST API 逐文件上传（每个请求几十 KB），见 §3 |
| API 批量上传时 `403 You have exceeded a secondary rate limit` | 并发 10 触发 GitHub 次级限流（不是核心配额耗尽） | 降到**串行 + 每次 0.25 s 间隔**；遇 403 指数退避 20/40/60 s；核心配额 5000/h，次级限流与并发数相关 |
| 校验时中文路径显示 `"MapTRv2_\346\223\215..."` | `git ls-tree`/`ls-files` 默认 `core.quotepath=true` | 加 `-c core.quotepath=false` |
| `git push` 被 `non-fast-forward` 拒绝 | API 上传造出新历史，本地未对齐 | `git fetch origin && git reset --mixed origin/main` |
| `.sh` 在 WSL 里报 `\r: command not found` | Windows 写过 CRLF | `git config core.autocrlf false`；本工程 67 个 `.sh`/20 个 `.py` 已核实全 LF |
| `git status` 在 WSL 里显示大量权限变更 | `/mnt/c` 挂载的 `core.filemode` 判断与 Windows 不一致 | 仓库内 `git config core.filemode false` |

---

## 4. WSL 专项注意事项（重点）

### 4.1 WSL 是首选 Git 操作端

本次实测：WSL 无代理环境变量，`github.com` / `api.github.com` 均 HTTP 200，`git ls-remote https://github.com/WayneCherish/VisionModel.git HEAD` 直接返回 `4efa054...\tHEAD`。Windows 侧反而受本地动态代理影响。

**建议**：只要涉及 push/fetch/clone，优先在 WSL 里做；Windows 侧只用来编辑文件。

### 4.2 WSL 侧身份与凭据需要单独配置

WSL 的 `git config --global --list` 为空，与 Windows 的全局身份不共享。首次在 WSL 提交前必须设置：

```bash
git config --global user.name "WayneCherish"
git config --global user.email "liuwei36@outlook.com"
git config --global core.autocrlf false
```

WSL 没有 credential helper，`~/.ssh` 下也没有私钥（只有 `known_hosts`）。若要用 HTTPS push，推荐**一次性 token URL**：

```bash
export GH_PAT='<YOUR_PAT>'
git push "https://x-access-token:${GH_PAT}@github.com/WayneCherish/VisionModel.git" main
```

> 本次实测：Windows 侧用这条命令成功推送 `4efa054..95946dc main -> main`；而 `git -c credential.helper='!f() { ... }'` 这种临时助手方式**实测失败**（`Invalid username or token`），不要抄。
> Token 不写进 `.git/config`，但会出现在命令行/进程列表里；用完立即在 GitHub → Settings → Developer settings 里 Revoke。

### 4.3 路径映射与双端同一仓库

| Windows 路径 | WSL 路径 |
|---|---|
| `C:/Users/Alienware/WorkBuddy/2026-12-06-08-11-30` | `/mnt/c/Users/Alienware/WorkBuddy/2026-12-06-08-11-30` |
| `C:/Users/Alienware/WorkBuddy/.../.local_nuscenes_credentials.md` | `/mnt/c/.../.local_nuscenes_credentials.md` |

注意：

- 两套路径指向**同一个仓库**，不要在两端同时 `git init` 或同时修改同一文件。
- Git Bash 里调用 WSL 用 `wsl -d UniAD -- bash -lc '...'`；WSL 里访问 Windows 文件用 `/mnt/c/...`。
- `/mnt/c` 是 drvfs 挂载，**文件名大小写不敏感**、权限语义不同 → 仓库内设 `core.filemode false`。
- WSL 里 `git config --global core.autocrlf false` 与 Windows 一致，避免 `.sh` 被转成 CRLF。

### 4.4 中文路径与 Git Bash 引号

- Git 默认把非 ASCII 路径转义成八进制（`\346\223\215`）。**校验、grep、脚本处理时一律加 `-c core.quotepath=false`**。
- Git Bash 里 heredoc 含反引号会被 shell 展开，导致 Python 补丁脚本静默失败。本次踩过：
  ```bash
  # 错误：heredoc 未加引号，`...` 被展开
  cat > /tmp/patch.py << EOF
  ...
  EOF
  # 正确：引号形式禁止展开
  cat > /tmp/patch.py << 'PYEOF'
  ...
  PYEOF
  ```
  更稳妥的做法：用 Write 工具生成独立 `.py` 文件，再由 WSL `python3` 执行。

---

## 5. 可复用命令速查

### 5.1 以后正常推送（推荐 WSL + HTTPS token）

```bash
# Windows 侧（本次实测成功）
export GH_PAT='<YOUR_PAT>'
git add -A && git commit -m "update"
git push "https://x-access-token:${GH_PAT}@github.com/WayneCherish/VisionModel.git" main

# WSL 侧（同一仓库，先配置身份）
wsl -d UniAD -- bash -lc 'cd /mnt/c/Users/Alienware/WorkBuddy/2026-12-06-08-11-30 && git config user.name "WayneCherish" && git config user.email "liuwei36@outlook.com" && git status --short --branch'
```

> 不要使用 `git -c credential.helper='!f() {...}; f'` 这种临时助手方式，本次实测认证失败；一次性 token URL 才可靠。

### 5.2 日常检查

```bash
# 本地状态
git status --short --branch

# 与远端差异
git fetch origin && git log --oneline --left-right HEAD...origin/main

# 中文路径文件清单
git -c core.quotepath=false ls-files

# 凭据/token 残留扫描（必须为空）
git grep -n -I -E 'github_pat_|ghp_|NUSC_PASSWORD|<YOUR_PAT>' -- . || echo CLEAN
grep -R -n 'github_pat_' .git/config || echo CLEAN
```

### 5.3 代理失效时的诊断顺序

```bash
env | grep -i proxy                 # 看动态端口
curl -sS -m 15 -o /dev/null -w '%{http_code}\n' https://github.com
curl -sS -m 15 -o /dev/null -w '%{http_code}\n' https://api.github.com
wsl -d UniAD -- bash -lc 'curl -sS -m 15 -o /dev/null -w "%{http_code}\n" https://github.com'
```

---

## 6. 凭据边界与状态

- **PAT**：仅通过环境变量 `GH_PAT` 传给一次性临时脚本；脚本运行后已删除；未写入 `.git/config`、仓库文件、文档或记忆文件；`git grep` 与 `.git/config` 扫描确认无残留。
- **nuScenes 凭据**：明文只在被 `.gitignore` 排除的 `.local_nuscenes_credentials.md` 中；手册与 WSL `docs/` 副本均已脱敏。
- **大文件**：`ckpts/`（463 MB）、`data/`、`inputs/`、`outputs/` 未上传；README 记录获取路径。
- **仓库状态**：本地 HEAD 与远端 HEAD 均为 `4efa0540704325fc6fe53c2e1d194ac15bcf0b1b`，工作树干净，111 个文件 blob SHA 逐项一致。
- **未做**：Git LFS、SSH key 推送配置、CI/CD——均非本次需求。

---

## 7. 一句话复盘

> 先用 WSL 试 `git ls-remote`；通了就正常 push，不通就走 REST API（空仓库先 bootstrap，再批量 blob/tree/commit，最后 `fetch + reset --mixed` 对齐历史）；全程 PAT 不落盘，中文路径加 `core.quotepath=false`，`.sh` 保持 LF。
