# Changes from the original version / 相较于原始版本的改动 / 原始版からの変更点
# - Kept the Japanese comments and added Chinese and English explanations / 保留日文注释，并补充中文和英文说明 / 日本語コメントを保持したまま、中国語と英語の説明を追加
# - Changed runtime logs to English, Chinese, and Japanese / 将运行日志改为英文、中文、日文三语显示 / 実行ログを英語・中国語・日本語の三語表示に変更
# - The core algorithm and training logic are unchanged / 未改变算法和训练处理主体 / アルゴリズムと学習処理の本体は変更していません
# Notice: this repository is organized for learning, errata review, and localization; the original code copyright belongs to the original authors and publisher / 声明：本仓库为学习、勘误和本地化整理，原始代码版权归原作者和出版社所有 / 注意: 本リポジトリは学習・正誤確認・ローカライズ整理のためのものであり、元コードの著作権は原著者および出版社に帰属します

import numpy as np
import matplotlib.pyplot as plt

# Load the training data / 读取训练数据 / 学習データを読み込む
train = np.loadtxt('data3.csv', delimiter=',', skiprows=1)
train_x = train[:,0:2]
train_y = train[:,2]

# Initialize the parameters / 初始化参数 / パラメータを初期化
theta = np.random.rand(4)

# Standardization / 标准化 / 標準化
mu = train_x.mean(axis=0)
sigma = train_x.std(axis=0)
def standardize(x):
    return (x - mu) / sigma

train_z = standardize(train_x)

# Add x0 and x3 / 添加 x0 和 x3 / x0とx3を加える
def to_matrix(x):
    x0 = np.ones([x.shape[0], 1])
    x3 = x[:,0,np.newaxis] ** 2
    return np.hstack([x0, x, x3])

X = to_matrix(train_z)

# Sigmoid function / Sigmoid 函数 / シグモイド関数
def f(x):
    return 1 / (1 + np.exp(-np.dot(x, theta)))

# Classification function / 分类函数 / 分類関数
def classify(x):
    return (f(x) >= 0.5).astype(np.int)

# Learning rate / 学习率 / 学習率
ETA = 1e-3

# Number of iterations / 迭代次数 / 繰り返し回数
epoch = 5000

# Number of updates / 更新次数 / 更新回数
count = 0

# Repeat training / 重复训练 / 学習を繰り返す
for _ in range(epoch):
    # Update parameters with stochastic gradient descent / 用随机梯度下降法更新参数 / 確率的勾配降下法でパラメータ更新
    p = np.random.permutation(X.shape[0])
    for x, y in zip(X[p,:], train_y[p]):
        theta = theta - ETA * (f(x) - y) * x

    # Output the log / 输出日志 / ログの出力
    count += 1
    print('iteration {} / 第{}次 / {}回目: theta = {}'.format(count, count, count, theta))

# Plot and check / 绘图确认 / プロットして確認
x1 = np.linspace(-2, 2, 100)
x2 = -(theta[0] + theta[1] * x1 + theta[3] * x1 ** 2) / theta[2]
plt.plot(train_z[train_y == 1, 0], train_z[train_y == 1, 1], 'o')
plt.plot(train_z[train_y == 0, 0], train_z[train_y == 0, 1], 'x')
plt.plot(x1, x2, linestyle='dashed')
plt.show()
