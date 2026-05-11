# Changes from the original version / 相较于原始版本的改动 / 原始版からの変更点
# - Kept the Japanese comments and added Chinese and English explanations / 保留日文注释，并补充中文和英文说明 / 日本語コメントを保持したまま、中国語と英語の説明を追加
# - Changed runtime logs to English, Chinese, and Japanese / 将运行日志改为英文、中文、日文三语显示 / 実行ログを英語・中国語・日本語の三語表示に変更
# - The core algorithm and training logic are unchanged / 未改变算法和训练处理主体 / アルゴリズムと学習処理の本体は変更していません
# Notice: this repository is organized for learning, errata review, and localization; the original code copyright belongs to the original authors and publisher / 声明：本仓库为学习、勘误和本地化整理，原始代码版权归原作者和出版社所有 / 注意: 本リポジトリは学習・正誤確認・ローカライズ整理のためのものであり、元コードの著作権は原著者および出版社に帰属します

import numpy as np
import matplotlib.pyplot as plt

# True function / 真实函数 / 真の関数
def g(x):
    return 0.1 * (x ** 3 + x ** 2 + x)

# Prepare an appropriate amount of training data by adding noise to the true function / 准备适量的训练数据，并在真实函数上加入噪声 / 真の関数にノイズを加えた学習データを適当な数だけ用意する
train_x = np.linspace(-2, 2, 8)
train_y = g(train_x) + np.random.randn(train_x.size) * 0.05

# Standardization / 标准化 / 標準化
mu = train_x.mean()
sigma = train_x.std()
def standardize(x):
    return (x - mu) / sigma

train_z = standardize(train_x)

# Create the training data matrix / 构造训练数据矩阵 / 学習データの行列を作る
def to_matrix(x):
    return np.vstack([
        np.ones(x.size),
        x,
        x ** 2,
        x ** 3,
        x ** 4,
        x ** 5,
        x ** 6,
        x ** 7,
        x ** 8,
        x ** 9,
        x ** 10
    ]).T

X = to_matrix(train_z)

# Initialize the parameters / 初始化参数 / パラメータの初期化
theta = np.random.randn(X.shape[1])

# Prediction function / 预测函数 / 予測関数
def f(x):
    return np.dot(x, theta)

# Objective function / 目标函数 / 目的関数
def E(x, y):
    return 0.5 * np.sum((y - f(x)) ** 2)

# Regularization constant / 正则化常数 / 正則化定数
LAMBDA = 0.5

# Learning rate / 学习率 / 学習率
ETA = 1e-4

# Error / 误差 / 誤差
diff = 1

# Repeat training without applying regularization / 不应用正则化，重复训练 / 正則化を適用せずに学習を繰り返す
error = E(X, train_y)
while diff > 1e-6:
    theta = theta - ETA * (np.dot(f(X) - train_y, X))

    current_error = E(X, train_y)
    diff = error - current_error
    error = current_error

theta1 = theta

# Repeat training with regularization applied / 应用正则化，重复训练 / 正則化を適用して学習を繰り返す
theta = np.random.randn(X.shape[1])
diff = 1
error = E(X, train_y)
while diff > 1e-6:
    reg_term = LAMBDA * np.hstack([0, theta[1:]])
    theta = theta - ETA * (np.dot(f(X) - train_y, X) + reg_term)

    current_error = E(X, train_y)
    diff = error - current_error
    error = current_error

theta2 = theta

# Plot and check / 绘图确认 / プロットして確認
plt.plot(train_z, train_y, 'o')
z = standardize(np.linspace(-2, 2, 100))
theta = theta1 # Without regularization / 无正则化 / 正則化なし
plt.plot(z, f(to_matrix(z)), linestyle='dashed')
theta = theta2 # With regularization / 有正则化 / 正則化あり
plt.plot(z, f(to_matrix(z)))
plt.show()
