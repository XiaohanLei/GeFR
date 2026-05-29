#!/usr/bin/env bash
# manage_robots.sh
# Usage:
#   ./manage_robots.sh run           # 启动并在前台运行，按 Ctrl+C 同时停止所有子进程
#   ./manage_robots.sh start         # 在后台启动（输出写到 logs/），脚本返回
#   ./manage_robots.sh stop          # 停止后台启动的进程（读取 pids.txt）
#   ./manage_robots.sh status        # 显示各进程是否在运行
#   ./manage_robots.sh open-terminals# 如果有 gnome-terminal，为每个命令打开一个终端窗口并运行

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIDS_FILE="${BASE_DIR}/pids.txt"
LOG_DIR="${BASE_DIR}/logs"

# === 在这里放你的命令列表（按需修改 python / venv 路径） ===
cmds=(
"python scripts/robot_node.py --robot='xarmwog' --robot_port=6001"
# "/home/mcc/miniconda3/envs/py310/bin/python scripts/robot_node.py --robot='xhand' --robot_port=6002"
"python scripts/robot_node.py --robot='xarmwog' --robot_port=6003 --no-right"
# "/home/mcc/miniconda3/envs/py310/bin/python scripts/robot_node.py --robot='xhand' --robot_port=6004 --no-right"
# "python scripts/launch_camera_nodes.py"
)
# =================================================================

mkdir -p "$LOG_DIR"

function start_bg() {
  # 后台启动，日志写 logs/
  rm -f "$PIDS_FILE"
  for i in "${!cmds[@]}"; do
    logfile="${LOG_DIR}/cmd_$((i+1)).log"
    echo "Starting [${i}] -> ${cmds[i]}  (log: ${logfile})"
    # 使用 nohup + bash -c 启动，防止挂断
    nohup bash -lc "${cmds[i]}" >"${logfile}" 2>&1 &
    echo $! >> "$PIDS_FILE"
  done
  echo "Started ${#cmds[@]} processes, pids saved to ${PIDS_FILE}."
  echo "查看日志: tail -f ${LOG_DIR}/cmd_1.log (或其他 log 文件)"
}

function run_foreground() {
  # 前台运行（子进程为脚本的直接子进程），按 Ctrl+C 停止所有
  rm -f "$PIDS_FILE"
  pids=()
  for i in "${!cmds[@]}"; do
    logfile="${LOG_DIR}/cmd_$((i+1)).log"
    echo "Foreground start [${i}] -> ${cmds[i]}  (log: ${logfile})"
    bash -lc "${cmds[i]}" >"${logfile}" 2>&1 &
    pids+=($!)
    echo ${pids[-1]} >> "$PIDS_FILE"
  done

  # 捕获 SIGINT/SIGTERM，转为停止所有子进程
  trap 'echo "Stopping children..."; kill_children; exit 0' INT TERM

  echo "All started in foreground. Press Ctrl+C to stop them all."
  # 等待所有子进程结束（或 Ctrl+C）
  wait
}

function kill_children() {
  if [[ -f "$PIDS_FILE" ]]; then
    while read -r pid; do
      if [[ -n "$pid" ]]; then
        if kill -0 "$pid" 2>/dev/null; then
          echo "Killing $pid"
          kill "$pid" 2>/dev/null || true
          sleep 0.5
          if kill -0 "$pid" 2>/dev/null; then
            echo "PID $pid still alive, force kill"
            kill -9 "$pid" 2>/dev/null || true
          fi
        fi
      fi
    done < "$PIDS_FILE"
    rm -f "$PIDS_FILE"
  else
    echo "No pids file (${PIDS_FILE}) found."
  fi
}

function stop_bg() {
  if [[ -f "$PIDS_FILE" ]]; then
    echo "Stopping processes listed in ${PIDS_FILE} ..."
    kill_children
    echo "Stopped."
  else
    echo "No pids file found at ${PIDS_FILE}. Nothing to stop."
  fi
}

function status() {
  if [[ -f "$PIDS_FILE" ]]; then
    echo "PIDs file: ${PIDS_FILE}"
    idx=1
    while read -r pid; do
      if [[ -z "$pid" ]]; then continue; fi
      if kill -0 "$pid" 2>/dev/null; then
        echo "[$idx] PID $pid RUNNING  -> ${cmds[$((idx-1))]}"
      else
        echo "[$idx] PID $pid NOT RUNNING -> ${cmds[$((idx-1))]}"
      fi
      idx=$((idx+1))
    done < "$PIDS_FILE"
  else
    echo "No pids file. Use './manage_robots.sh start' to start background processes."
  fi
}

function open_terminals() {
  # 尝试用 gnome-terminal（Ubuntu 默认），每个命令打开一个新窗口
  if command -v gnome-terminal >/dev/null 2>&1; then
    for i in "${!cmds[@]}"; do
      title="cmd_$((i+1))"
      # keep terminal open after exit to see output
      gnome-terminal --title "$title" -- bash -lc "${cmds[i]}; echo; echo \"[${title}] exited. Press ENTER to close.\"; read -r" &
      sleep 0.1
    done
    echo "Opened ${#cmds[@]} gnome-terminal windows."
  else
    echo "gnome-terminal 未安装或不可用，无法打开 GUI 终端。"
    echo "请使用 './manage_robots.sh start' 在后台启动，或安装 gnome-terminal。"
  fi
}

case "$1" in
  start)
    start_bg
    ;;
  run)
    run_foreground
    ;;
  stop)
    stop_bg
    ;;
  status)
    status
    ;;
  open-terminals)
    open_terminals
    ;;
  *)
    echo "Usage: $0 {run|start|stop|status|open-terminals}"
    exit 2
    ;;
esac
