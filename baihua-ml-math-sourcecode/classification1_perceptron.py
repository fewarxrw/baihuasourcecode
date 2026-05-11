# Changes from the original version / 相较于原始版本的改动 / 原始版からの変更点
# - Kept the Japanese comments and added Chinese and English explanations / 保留日文注释，并补充中文和英文说明 / 日本語コメントを保持したまま、中国語と英語の説明を追加
# - Changed runtime logs to English, Chinese, and Japanese / 将运行日志改为英文、中文、日文三语显示 / 実行ログを英語・中国語・日本語の三語表示に変更
# - The core algorithm and training logic are unchanged / 未改变算法和训练处理主体 / アルゴリズムと学習処理の本体は変更していません
# Notice: this repository is organized for learning, errata review, and localization; the original code copyright belongs to the original authors and publisher / 声明：本仓库为学习、勘误和本地化整理，原始代码版权归原作者和出版社所有 / 注意: 本リポジトリは学習・正誤確認・ローカライズ整理のためのものであり、元コードの著作権は原著者および出版社に帰属します

import numpy as np
import matplotlib.pyplot as plt

# Load the training data / 读取训练数据 / 学習データを読み込む
train = np.loadtxt('images1.csv', delimiter=',', skiprows=1)
train_x = train[:,0:2]
train_y = train[:,2]

# Initialize the weights / 初始化权重 / 重みの初期化
w = np.random.rand(2)

# Discriminant function / 判别函数 / 識別関数
def f(x):
    if np.dot(w, x) >= 0:
        return 1
    else:
        return -1

# Number of iterations / 迭代次数 / 繰り返し回数
epoch = 10

# Number of updates / 更新次数 / 更新回数
count = 0

# Learn the weights / 学习权重 / 重みを学習する
for _ in range(epoch):
    for x, y in zip(train_x, train_y):
        if f(x) != y:
            w = w + y * x

            # Output the log / 输出日志 / ログの出力
            count += 1
            print('iteration {} / 第{}次 / {}回目: w = {}'.format(count, count, count, w))

# Plot and check / 绘图确认 / プロットして確認
x1 = np.arange(0, 500)
plt.plot(train_x[train_y ==  1, 0], train_x[train_y ==  1, 1], 'o')
plt.plot(train_x[train_y == -1, 0], train_x[train_y == -1, 1], 'x')
plt.plot(x1, -w[0] / w[1] * x1, linestyle='dashed')
plt.show()
