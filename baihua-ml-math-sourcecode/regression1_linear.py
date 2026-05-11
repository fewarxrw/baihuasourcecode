# Changes from the original version / 相较于原始版本的改动 / 原始版からの変更点
# - Kept the Japanese comments and added Chinese and English explanations / 保留日文注释，并补充中文和英文说明 / 日本語コメントを保持したまま、中国語と英語の説明を追加
# - Changed runtime logs to English, Chinese, and Japanese / 将运行日志改为英文、中文、日文三语显示 / 実行ログを英語・中国語・日本語の三語表示に変更
# - The core algorithm and training logic are unchanged / 未改变算法和训练处理主体 / アルゴリズムと学習処理の本体は変更していません
# Notice: this repository is organized for learning, errata review, and localization; the original code copyright belongs to the original authors and publisher / 声明：本仓库为学习、勘误和本地化整理，原始代码版权归原作者和出版社所有 / 注意: 本リポジトリは学習・正誤確認・ローカライズ整理のためのものであり、元コードの著作権は原著者および出版社に帰属します

import numpy as np
import matplotlib.pyplot as plt

# Load the training data / 读取训练数据 / 学習データを読み込む
train = np.loadtxt('click.csv', delimiter=',', dtype='int', skiprows=1)
train_x = train[:,0]
train_y = train[:,1]

# Standardization / 标准化 / 標準化
mu = train_x.mean()
sigma = train_x.std()
def standardize(x):
    return (x - mu) / sigma

train_z = standardize(train_x)

# Initialize the parameters / 初始化参数 / パラメータを初期化
theta0 = np.random.rand()
theta1 = np.random.rand()

# Prediction function / 预测函数 / 予測関数
def f(x):
    return theta0 + theta1 * x

# Objective function / 目标函数 / 目的関数
def E(x, y):
    return 0.5 * np.sum((y - f(x)) ** 2)

# Learning rate / 学习率 / 学習率
ETA = 1e-3

# Difference in error / 误差差值 / 誤差の差分
diff = 1

# Number of updates / 更新次数 / 更新回数
count = 0

# Repeat parameter updates until the error difference is 0.01 or less / 重复更新参数，直到误差差值小于等于 0.01 / 誤差の差分が0.01以下になるまでパラメータ更新を繰り返す
error = E(train_z, train_y)
while diff > 1e-2:
    # Save the update result in temporary variables / 将更新结果保存到临时变量 / 更新結果を一時変数に保存
    tmp_theta0 = theta0 - ETA * np.sum((f(train_z) - train_y))
    tmp_theta1 = theta1 - ETA * np.sum((f(train_z) - train_y) * train_z)

    # Update the parameters / 更新参数 / パラメータを更新
    theta0 = tmp_theta0
    theta1 = tmp_theta1

    # Calculate the difference from the previous error / 计算与上一次误差的差值 / 前回の誤差との差分を計算
    current_error = E(train_z, train_y)
    diff = error - current_error
    error = current_error

    # Output the log / 输出日志 / ログの出力
    count += 1
    log = 'iteration {} / 第{}次 / {}回目: theta0 = {:.3f}, theta1 = {:.3f}, difference / 差值 / 差分 = {:.4f}'
    print(log.format(count, count, count, theta0, theta1, diff))

# Plot and check / 绘图确认 / プロットして確認
x = np.linspace(-3, 3, 100)
plt.plot(train_z, train_y, 'o')
plt.plot(x, f(x))
plt.show()
