# Changes from the original version / 相较于原始版本的改动 / 原始版からの変更点
# - Kept the Japanese comments and added Chinese and English explanations / 保留日文注释，并补充中文和英文说明 / 日本語コメントを保持したまま、中国語と英語の説明を追加
# - Changed runtime logs to English, Chinese, and Japanese / 将运行日志改为英文、中文、日文三语显示 / 実行ログを英語・中国語・日本語の三語表示に変更
# - Replaced np.int, removed in newer NumPy versions, with int / 将新版 NumPy 已删除的 np.int 替换为 int / NumPy新版本で削除されたnp.intをintへ置換
# - Added a note that pure NumPy training can take time / 增加纯 NumPy 长时间训练的提示注释 / 純NumPyの長時間学習であることを示す注意コメントを追加
# - The core algorithm and training logic are unchanged / 未改变算法和训练处理主体 / アルゴリズムと学習処理の本体は変更していません
# Notice: this repository is organized for learning, errata review, and localization; the original code copyright belongs to the original authors and publisher / 声明：本仓库为学习、勘误和本地化整理，原始代码版权归原作者和出版社所有 / 注意: 本リポジトリは学習・正誤確認・ローカライズ整理のためのものであり、元コードの著作権は原著者および出版社に帰属します

import numpy as np
import math

# Number of training samples / 训练数据数量 / 学習データの数
N = 1000

# (The seed is fixed to make training reproducible; it is not necessary in normal use.) / （为了使训练具有可复现性而固定随机种子；实际使用时并非必需。） / (学習に再現性をもたせるために シードを固定しています。本来は不要です)
np.random.seed(1)

# Generate appropriate training data and ground-truth labels / 生成适量的训练数据和正确标签 / 適当な学習データと正解ラベルを生成
TX = (np.random.rand(N, 2) * 1000).astype(np.int32) + 1
# Fix: np.int was deprecated after NumPy 1.20 and has been removed in current NumPy versions / 修复：np.int 在 NumPy 1.20 以后被弃用，当前版本已删除 / 修正: np.intはNumPy 1.20以降で非推奨、現在は削除済み
TY = (TX.min(axis=1) / TX.max(axis=1) <= 0.2).astype(int)[np.newaxis].T

# Calculate the mean and standard deviation / 计算均值和标准差 / 平均と標準偏差を計算
MU = TX.mean(axis=0)
SIGMA = TX.std(axis=0)

# Standardization / 标准化 / 標準化
def standardize(X):
    return (X - MU) / SIGMA

TX = standardize(TX)

# Weights and biases / 权重和偏置 / 重みとバイアス
W1 = np.random.randn(2, 2) # Layer 1 weights / 第 1 层权重 / 第1層重み
W2 = np.random.randn(2, 2) # Layer 2 weights / 第 2 层权重 / 第2層重み
W3 = np.random.randn(1, 2) # Layer 3 weights / 第 3 层权重 / 第3層重み
b1 = np.random.randn(2)    # Layer 1 bias / 第 1 层偏置 / 第1層バイアス
b2 = np.random.randn(2)    # Layer 2 bias / 第 2 层偏置 / 第2層バイアス
b3 = np.random.randn(1)    # Layer 3 bias / 第 3 层偏置 / 第3層バイアス

# Sigmoid function / Sigmoid 函数 / シグモイド関数
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

# Forward propagation / 前向传播 / 順伝播
def forward(X0):
    Z1 = np.dot(X0, W1.T) + b1
    X1 = sigmoid(Z1)
    Z2 = np.dot(X1, W2.T) + b2
    X2 = sigmoid(Z2)
    Z3 = np.dot(X2, W3.T) + b3
    X3 = sigmoid(Z3)

    return Z1, X1, Z2, X2, Z3, X3

# Derivative of the sigmoid function / Sigmoid 函数的导数 / シグモイド関数の微分
def dsigmoid(x):
    return (1.0 - sigmoid(x)) * sigmoid(x)

# Output-layer delta / 输出层的 delta / 出力層のデルタ
def delta_output(Z, Y):
    return (sigmoid(Z) - Y) * dsigmoid(Z)

# Hidden-layer delta / 隐藏层的 delta / 隠れ層のデルタ
def delta_hidden(Z, D, W):
    return dsigmoid(Z) * np.dot(D, W)

# Backpropagation / 反向传播 / 逆伝播
def backward(Y, Z3, Z2, Z1):
    D3 = delta_output(Z3, Y)
    D2 = delta_hidden(Z2, D3, W3)
    D1 = delta_hidden(Z1, D2, W2)

    return D3, D2, D1

# Learning rate / 学习率 / 学習率
ETA = 0.001

# Derivative of the objective function with respect to weights / 目标函数对权重的导数 / 目的関数の重みでの微分
def dweight(D, X):
    return np.dot(D.T, X)

# Derivative of the objective function with respect to biases / 目标函数对偏置的导数 / 目的関数のバイアスでの微分
def dbias(D):
    return D.sum(axis=0)

# Update the parameters / 更新参数 / パラメータの更新
def update_parameters(D3, X2, D2, X1, D1, X0):
    global W3, W2, W1, b3, b2, b1

    W3 = W3 - ETA * dweight(D3, X2)
    W2 = W2 - ETA * dweight(D2, X1)
    W1 = W1 - ETA * dweight(D1, X0)

    b3 = b3 - ETA * dbias(D3)
    b2 = b2 - ETA * dbias(D2)
    b1 = b1 - ETA * dbias(D1)

# Training / 训练 / 学習
def train(X, Y):
    # Forward propagation / 前向传播 / 順伝播
    Z1, X1, Z2, X2, Z3, X3 = forward(X)

    # Backpropagation / 反向传播 / 逆伝播
    D3, D2, D1 = backward(Y, Z3, Z2, Z1)

    # Update the parameters / 更新参数 / パラメータの更新
    update_parameters(D3, X2, D2, X1, D1, X)

# Number of iterations / 迭代次数 / 繰り返し回数
EPOCH = 30000

# Prediction / 预测 / 予測
def predict(X):
    return forward(X)[-1]

# Objective function / 目标函数 / 目的関数
def E(Y, X):
    return 0.5 * ((Y - predict(X)) ** 2).sum()

# Mini-batch size / 小批量大小 / ミニバッチ数
BATCH = 100

# Note: this trains for 30,000 epochs with pure NumPy, so it can take some time / 注意：这里用纯 NumPy 训练 30000 轮，运行会比较慢 / 注意: 30000エポックを純粋なNumPyで学習するため時間がかかります
for epoch in range(1, EPOCH + 1):
    # Get random indices for mini-batch training / 获取用于小批量训练的随机索引 / ミニバッチ学習用にランダムなインデックスを取得
    p = np.random.permutation(len(TX))

    # Take out data for each mini-batch and train / 按小批量大小取出数据并训练 / ミニバッチの数分だけデータを取り出して学習
    for i in range(math.ceil(len(TX) / BATCH)):
        indice = p[i*BATCH:(i+1)*BATCH]
        X0 = TX[indice]
        Y  = TY[indice]

        train(X0, Y)

    # Keep a log / 记录日志 / ログを残す
    if epoch % 1000 == 0:
        log = 'error / 误差 / 誤差 = {:8.4f} (epoch {:5d} / 第{:5d}轮 / {:5d}エポック目)'
        print(log.format(E(TY, TX), epoch, epoch, epoch))

# Classifier / 分类器 / 分類器
def classify(X):
    # Fix: np.int was deprecated after NumPy 1.20 and has been removed in current NumPy versions / 修复：np.int 在 NumPy 1.20 以后被弃用，当前版本已删除 / 修正: np.intはNumPy 1.20以降で非推奨、現在は削除済み
    return (predict(X) > 0.8).astype(int)

# Generate test data / 生成测试数据 / テストデータ生成
TEST_N = 1000
testX = (np.random.rand(TEST_N, 2) * 1000).astype(np.int32) + 1
# Fix: np.int was deprecated after NumPy 1.20 and has been removed in current NumPy versions / 修复：np.int 在 NumPy 1.20 以后被弃用，当前版本已删除 / 修正: np.intはNumPy 1.20以降で非推奨、現在は削除済み
testY = (testX.min(axis=1) / testX.max(axis=1) <= 0.2).astype(int)[np.newaxis].T

# Calculate accuracy / 计算准确率 / 精度計算
accuracy = (classify(standardize(testX)) == testY).sum() / TEST_N
print('accuracy / 准确率 / 精度: {}%'.format(accuracy * 100))
