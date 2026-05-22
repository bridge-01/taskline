import json
import re
import time
import uuid
from datetime import date, datetime
from difflib import SequenceMatcher
from pathlib import Path

import streamlit as st

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


TASKS_FILE = Path("tasks.json")
CONFIG_FILE = Path("config.json")

DEFAULT_CONFIG = {
    "api_key": "",
    "base_url": "https://api.openai.com/v1",
    "model": "gpt-4o-mini",
}

DIFFICULTY_BY_ENERGY = {
    "High": {"简单", "中等", "困难"},
    "Medium": {"简单", "中等"},
    "Low": {"简单"},
}


def load_json(path, default):
    if not path.exists():
        save_json(path, default)
        return default
    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except (json.JSONDecodeError, OSError):
        st.error(f"{path.name} 读取失败，已使用默认数据。")
        return default


def save_json(path, data):
    try:
        with path.open("w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=2)
    except OSError as exc:
        st.error(f"保存 {path.name} 失败：{exc}")


def load_tasks():
    tasks = load_json(TASKS_FILE, [])
    return tasks if isinstance(tasks, list) else []


def load_config():
    config = load_json(CONFIG_FILE, DEFAULT_CONFIG.copy())
    return {**DEFAULT_CONFIG, **config}


def call_llm(messages, config, temperature=0.2, json_mode=False, timeout=40):
    if OpenAI is None:
        raise RuntimeError("未安装 openai，请先运行：pip install openai")
    if not config.get("api_key"):
        raise RuntimeError("请先在侧边栏填写并保存 API Key。")

    client = OpenAI(
        api_key=config["api_key"],
        base_url=config.get("base_url") or DEFAULT_CONFIG["base_url"],
        timeout=timeout,
    )
    kwargs = {
        "model": config.get("model") or DEFAULT_CONFIG["model"],
        "messages": messages,
        "temperature": temperature,
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    response = client.chat.completions.create(**kwargs)
    return response.choices[0].message.content.strip()


def parse_json_payload(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            raise ValueError("AI 未返回 JSON 对象。")
        return json.loads(match.group(0))


def normalize_name(name):
    return re.sub(r"\s+", "", name or "").lower()


def find_task(tasks, task_name):
    target = normalize_name(task_name)
    best_task, best_score = None, 0
    for task in tasks:
        current = normalize_name(task.get("name", ""))
        if not current:
            continue
        if target in current or current in target:
            return task
        score = SequenceMatcher(None, target, current).ratio()
        if score > best_score:
            best_task, best_score = task, score
    return best_task if best_score >= 0.72 else None


def extract_progress_update(user_text, config):
    prompt = """
你是任务进度解析器。只返回合法 JSON，不要返回 Markdown。
从用户自然语言中提取任务更新，schema 必须是：
{
  "task_name": "提取出的任务标准名称",
  "increment_completed": 23,
  "unit": "道",
  "estimated_total": 100,
  "user_specified_total": null
}
规则：
1. increment_completed 必须是本次新增完成量，数字类型。
2. 如果用户明确说了总量，user_specified_total 填数字，estimated_total 仍可给同值。
3. 如果用户没说总量，user_specified_total 为 null，并基于常识估算 estimated_total。
4. unit 使用中文短单位；无法判断时用“项”。
"""
    content = call_llm(
        [
            {"role": "system", "content": prompt},
            {"role": "user", "content": user_text},
        ],
        config,
        json_mode=True,
    )
    data = parse_json_payload(content)
    required = ["task_name", "increment_completed", "unit", "estimated_total", "user_specified_total"]
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"AI JSON 缺少字段：{', '.join(missing)}")
    data["increment_completed"] = float(data["increment_completed"])
    data["estimated_total"] = float(data["estimated_total"])
    if data["user_specified_total"] is not None:
        data["user_specified_total"] = float(data["user_specified_total"])
    return data


def apply_progress_update(tasks, update):
    task = find_task(tasks, update["task_name"])
    increment = max(0, update["increment_completed"])
    total = update["user_specified_total"] or update["estimated_total"] or increment
    total_source = "用户指定" if update["user_specified_total"] is not None else "AI估算"

    if task:
        task["completed"] = float(task.get("completed") or 0) + increment
        task["unit"] = task.get("unit") or update["unit"] or "项"
        if not task.get("total"):
            task["total"] = total
            task["total_source"] = total_source
        if update["user_specified_total"] is not None:
            task["total"] = update["user_specified_total"]
            task["total_source"] = "用户指定"
        return f"已更新任务：{task['name']}，新增 {increment:g} {task.get('unit', '项')}。"

    new_task = {
        "id": str(uuid.uuid4()),
        "name": update["task_name"],
        "due_date": str(date.today()),
        "importance": "中",
        "difficulty": "中等",
        "estimated_hours": 1.0,
        "total": total,
        "completed": increment,
        "unit": update["unit"] or "项",
        "total_source": total_source,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    tasks.append(new_task)
    return f"已创建新任务：{new_task['name']}，进度 {increment:g}/{total:g} {new_task['unit']}。"


def progress_ratio(task):
    total = float(task.get("total") or 0)
    completed = float(task.get("completed") or 0)
    if total <= 0:
        return 0
    return min(completed / total, 1)


def importance_score(value):
    return {"低": 1, "中": 2, "高": 3}.get(value, 2)


def urgency_score(task):
    try:
        due = datetime.strptime(task.get("due_date", ""), "%Y-%m-%d").date()
        days_left = (due - date.today()).days
    except ValueError:
        days_left = 30
    if days_left < 0:
        return 6
    if days_left == 0:
        return 5
    if days_left <= 2:
        return 4
    if days_left <= 7:
        return 3
    if days_left <= 14:
        return 2
    return 1


def choose_candidate_tasks(tasks, energy):
    allowed = DIFFICULTY_BY_ENERGY[energy]
    unfinished = [task for task in tasks if progress_ratio(task) < 1 and task.get("difficulty") in allowed]
    ranked = sorted(
        unfinished,
        key=lambda task: (urgency_score(task), importance_score(task.get("importance")), progress_ratio(task)),
        reverse=True,
    )
    return ranked[:3]


def generate_plan(tasks, available_minutes, energy, config):
    task_text = json.dumps(tasks, ensure_ascii=False, indent=2)
    prompt = f"""
你是“外置大脑”行动教练，目标是帮用户克服任务冻结。
用户当前可用 {available_minutes} 分钟，精力状态 {energy}。
请基于候选任务生成 Markdown 格式的“闭眼行动指南”：
- 先选出最适合立刻开始的 1 个主任务，并说明原因。
- 给出分钟级步骤，颗粒度要小到无需思考即可执行。
- 包含启动前 2 分钟、专注执行、卡住时替代动作、结束复盘。
- 语气减压、具体、短句。

候选任务 JSON：
{task_text}
"""
    return call_llm([{"role": "user", "content": prompt}], config, temperature=0.4)


def inject_css():
    st.markdown(
        """
        <style>
        .main {background: linear-gradient(135deg, #f8fafc 0%, #eef2ff 100%);}
        .block-container {padding-top: 2rem; max-width: 1180px;}
        .hero {
            padding: 1.2rem 1.4rem; border-radius: 24px;
            background: linear-gradient(135deg, #4f46e5, #06b6d4);
            color: white; box-shadow: 0 18px 45px rgba(79,70,229,.22);
        }
        .task-card {
            padding: 1rem 1.1rem; border: 1px solid rgba(148,163,184,.28);
            border-radius: 20px; background: rgba(255,255,255,.88);
            box-shadow: 0 10px 30px rgba(15,23,42,.06); margin-bottom: .8rem;
        }
        .pill {
            display: inline-block; padding: .22rem .55rem; border-radius: 999px;
            background: #eef2ff; color: #4338ca; font-size: .78rem; margin-right: .35rem;
        }
        .muted {color: #64748b; font-size: .9rem;}
        div.stButton > button {
            border-radius: 999px; border: none; background: #4f46e5; color: white;
            box-shadow: 0 8px 20px rgba(79,70,229,.22);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_task_card(task):
    ratio = progress_ratio(task)
    completed = float(task.get("completed") or 0)
    total = float(task.get("total") or 0)
    unit = task.get("unit") or "项"
    with st.container(border=False):
        st.markdown(
            f"""
            <div class="task-card">
              <h4 style="margin:0 0 .35rem 0;">{task.get('name', '未命名任务')}</h4>
              <span class="pill">重要：{task.get('importance', '中')}</span>
              <span class="pill">难度：{task.get('difficulty', '中等')}</span>
              <span class="pill">截止：{task.get('due_date', '未设置')}</span>
              <span class="pill">总量：{task.get('total_source', '用户指定')}</span>
              <p class="muted">预计耗时：{task.get('estimated_hours', 0)} 小时</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(ratio, text=f"{ratio:.0%} · {completed:g}/{total:g} {unit}")


def sidebar_config():
    config = load_config()
    with st.sidebar:
        st.header("⚙️ API 配置")
        api_key = st.text_input("API Key", value=config.get("api_key", ""), type="password")
        base_url = st.text_input("Base URL", value=config.get("base_url", DEFAULT_CONFIG["base_url"]))
        model = st.text_input("Model Name", value=config.get("model", DEFAULT_CONFIG["model"]))
        if st.button("保存配置", use_container_width=True):
            save_json(CONFIG_FILE, {"api_key": api_key, "base_url": base_url, "model": model})
            st.success("配置已保存。")
    return {"api_key": api_key, "base_url": base_url, "model": model}


def task_pool_tab(config):
    st.subheader("🧺 任务管理池")
    tasks = load_tasks()

    with st.container(border=True):
        st.markdown("#### 常规添加")
        with st.form("add_task_form", clear_on_submit=True):
            col1, col2 = st.columns(2)
            name = col1.text_input("任务名称")
            due_date = col2.date_input("截止日期", value=date.today())
            col3, col4, col5 = st.columns(3)
            importance = col3.selectbox("重要程度", ["高", "中", "低"], index=1)
            difficulty = col4.selectbox("难度级别", ["简单", "中等", "困难"], index=1)
            estimated_hours = col5.number_input("预计总耗时（小时）", min_value=0.1, value=1.0, step=0.5)
            col6, col7, col8 = st.columns(3)
            total = col6.number_input("任务总量（可选）", min_value=0.0, value=0.0, step=1.0)
            completed = col7.number_input("已完成", min_value=0.0, value=0.0, step=1.0)
            unit = col8.text_input("单位", value="项")
            submitted = st.form_submit_button("添加任务")
        if submitted:
            if not name.strip():
                st.error("请填写任务名称。")
            else:
                tasks.append(
                    {
                        "id": str(uuid.uuid4()),
                        "name": name.strip(),
                        "due_date": str(due_date),
                        "importance": importance,
                        "difficulty": difficulty,
                        "estimated_hours": estimated_hours,
                        "total": total or 1,
                        "completed": completed,
                        "unit": unit.strip() or "项",
                        "total_source": "用户指定" if total else "未指定",
                        "created_at": datetime.now().isoformat(timespec="seconds"),
                    }
                )
                save_json(TASKS_FILE, tasks)
                st.success("任务已添加。")
                st.rerun()

    with st.container(border=True):
        st.markdown("#### 🤖 AI 自然语言快速更新")
        update_text = st.text_area("例如：今天 CCF PTA 刷题完成了 23 道，总共 120 道", height=90)
        if st.button("让 AI 更新进度", use_container_width=True):
            if not update_text.strip():
                st.error("请先输入进度描述。")
            else:
                try:
                    update = extract_progress_update(update_text, config)
                    message = apply_progress_update(tasks, update)
                    save_json(TASKS_FILE, tasks)
                    st.success(message)
                    st.json(update, expanded=False)
                    st.rerun()
                except Exception as exc:
                    st.error(f"进度更新失败：{exc}")

    st.markdown("#### 当前任务")
    if not tasks:
        st.info("任务池为空。先添加一个任务，或用自然语言让 AI 创建。")
    for task in tasks:
        render_task_card(task)


def planner_tab(config):
    st.subheader("🧠 外置大脑规划区")
    tasks = load_tasks()
    col1, col2 = st.columns([2, 1])
    available_minutes = col1.slider("当前可用时间（分钟）", 10, 180, 45, 5)
    energy = col2.selectbox("精力状态", ["High", "Medium", "Low"], index=1)

    candidates = choose_candidate_tasks(tasks, energy)
    with st.container(border=True):
        st.markdown("#### 候选任务")
        if candidates:
            for task in candidates:
                st.write(f"- **{task['name']}** · 截止 {task.get('due_date')} · 进度 {progress_ratio(task):.0%}")
        else:
            st.info("当前精力状态下没有可规划的未完成任务。")

    if st.button("生成闭眼行动指南", disabled=not candidates, use_container_width=True):
        try:
            with st.spinner("AI 正在拆成无需思考的小步骤……"):
                st.session_state["last_plan"] = generate_plan(candidates, available_minutes, energy, config)
        except Exception as exc:
            st.error(f"生成计划失败：{exc}")

    if st.session_state.get("last_plan"):
        st.markdown("#### ✅ 闭眼行动指南")
        st.markdown(st.session_state["last_plan"])
        render_timer()


def render_timer():
    st.markdown("#### 🍅 闭眼行动计时器")
    focus_minutes = st.number_input("专注分钟数", min_value=1, max_value=180, value=25, step=5)
    placeholder = st.empty()
    if st.button("开始专注", use_container_width=True):
        end_at = time.time() + int(focus_minutes * 60)
        while True:
            remaining = max(0, int(end_at - time.time()))
            minutes, seconds = divmod(remaining, 60)
            placeholder.metric("剩余时间", f"{minutes:02d}:{seconds:02d}")
            if remaining <= 0:
                st.success("时间到。做得很好，先停下来记录一句进展。")
                break
            time.sleep(1)


def main():
    st.set_page_config(page_title="外置大脑", page_icon="🧠", layout="wide")
    inject_css()
    config = sidebar_config()

    st.markdown(
        """
        <div class="hero">
          <h1 style="margin:0;">🧠 外置大脑</h1>
          <p style="margin:.35rem 0 0 0;">抗延迟智能任务 GUI 调度器：把模糊压力变成下一步动作。</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")

    tab1, tab2 = st.tabs(["任务管理池", "AI Planner"])
    with tab1:
        task_pool_tab(config)
    with tab2:
        planner_tab(config)


if __name__ == "__main__":
    main()
