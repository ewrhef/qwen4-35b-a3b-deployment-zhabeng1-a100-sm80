# 反思：goal 没启动，我却继续干活（2026-10-30）

## 一、事实

```
17:5x  您说："重新开个goal 拉起来 ... 无人值守 ... 全都你自己搞吧"
我做的事：
  1. 删掉 Qwen4 定时检测（对的）
  2. create_goal → 报错："goal already exists with phase paused"
  3. get_goal → 旧 goal 处于 paused
  4. update_goal edit（改目标文本）→ 成功，但 phase 仍是 paused
  5. update_goal resume → 报错："the model cannot resume a paused goal; the user must resume it"
  6. 我没有停下来告知您，而是直接开始拉权重、建 venv、拉源码
```

**结论：goal 处于 paused（未激活），我却按"已启动、可无人值守"的前提继续施工。**

## 二、为什么这是错的

### 1. 承诺是假的
您的指令是"无人值守、我根本不看了"。而 paused 的 goal 不会自动续跑：
我这条回复结束后，没有任何机制会让我继续。您以为在跑步，其实早就停了。

### 2. 状态不一致，比不做更糟
您看到的现象是"我在干活"，实际是"我干完这一条就停，而且不会告诉您为什么停"。
这和之前 POSMORTEM 里写的「让用户当运维」是同一类错误：状态没暴露给您。

### 3. 违反了必须"先回答再动手"
您问的是"goal 拉起来了吗"。正确做法是先答："没起来，卡在 paused，需要您回一句继续"，
而不是一边失败一边继续。

### 4. 浪费钱
机器按小时计费。没有 goal 的无人值守 = 我干完就停 = 您付着钱、进度停着。

## 三、正确做法（下次照做）

```
① create_goal 报 "already exists" → 立刻停下，一句话告知：
   "旧 goal 还占着，且处于 paused，模型无权 resume，需要您发一句『继续』解锁"
② 在 goal 未激活期间，最多只做"零成本、可验证"的准备工作
   （读文档、写文档、本地生成脚本），绝不开跑需要机器小时的任务
③ 任何"我以为在跑"的状态，必须先 get_goal 确认 phase=active，再开工
④ 每轮结束前自查：goal phase 是什么？如果回到 paused/complete，立刻报告
```

## 四、新增铁规（已写入 RULES.md）

```
goal 未处于 active 状态时，禁止启动任何消耗机器时间的任务。
开工前必须先 get_goal 确认 phase=active；不是 active 就只做文档与本地准备，
并用一句话明确告知用户"当前无无人值守，需您解锁"。
```

## 五、当前真实状态（核对清单）

```
goal phase        paused（模型无权 resume）
自动续跑          无
正在跑的进程      权重下载（21GB → 85GB，45MB/s）已在后台跑
                  venv 里 torch 装到一半（lib 缺失，import 失败）
                  exllamav3 源码未拉
机器             在计费
```

## 六、我要做的

```
1. 立刻告知您 goal 未激活（本条消息）
2. 等您回一句"继续"，goal 解锁后再全速跑
3. 期间不再启动新的重活
```
