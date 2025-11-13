import re
import ast
import matplotlib.pyplot as plt

LOG_FILE_PATH = "./halu_train_output.txt"
OUTPUT_IMG_PATH = "./halu_train_loss.png"

def parse_terminal_log(path):
    train_steps, train_losses, train_lr, train_grad = [], [], [], []
    val_steps, val_losses = [], []

    step_counter = 0

    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line.startswith("{") and line.endswith("}"):
            try:
                data = ast.literal_eval(line)
            except:
                continue

            if "loss" in data and "epoch" in data:
                train_steps.append(step_counter)
                train_losses.append(data["loss"])
                train_lr.append(data["learning_rate"])
                train_grad.append(data["grad_norm"])
                step_counter += 1
            elif "eval_loss" in data and "epoch" in data:
                val_steps.append(step_counter)
                val_losses.append(data["eval_loss"])

    return (train_steps, train_losses, train_lr, train_grad, val_steps, val_losses)

def plot_curves(train_steps, train_losses, train_lr, train_grad, val_steps, val_losses):
    # 去掉极值影响（只从第5个step开始画）
    trim_idx = 5
    t_steps = train_steps[trim_idx:]
    t_losses = train_losses[trim_idx:]
    t_lr = train_lr[trim_idx:]
    t_grad = train_grad[trim_idx:]

    plt.figure(figsize=(10, 6))

    # 子图1：Loss曲线
    plt.subplot(2, 1, 1)
    plt.plot(t_steps, t_losses, '-o', label="Train Loss", color="blue", markersize=4)
    plt.plot(val_steps, val_losses, '--o', label="Val Loss", color="orange", markersize=6)
    plt.ylabel("Loss")
    plt.xlabel("Step")
    plt.title("Training & Validation Loss")
    plt.grid(True)
    plt.legend()

    # 子图2：学习率和梯度范数
    plt.subplot(2, 1, 2)
    plt.plot(t_steps, t_lr, '-', label="Learning Rate", color="green", alpha=0.7)
    plt.plot(t_steps, t_grad, '-', label="Grad Norm", color="red", alpha=0.7)
    plt.ylabel("Value")
    plt.xlabel("Step")
    plt.title("Learning Rate & Gradient Norm")
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.savefig(OUTPUT_IMG_PATH, dpi=300)
    plt.show()
    print(f"[OK] 图已保存到 {OUTPUT_IMG_PATH}")

if __name__ == "__main__":
    t_steps, t_losses, t_lr, t_grad, v_steps, v_losses = parse_terminal_log(LOG_FILE_PATH)
    plot_curves(t_steps, t_losses, t_lr, t_grad, v_steps, v_losses)
