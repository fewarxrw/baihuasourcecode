# Changes from the original version / 相较于原始版本的改动 / 原始版からの変更点
# - Kept the Japanese comments and added Chinese and English explanations / 保留日文注释，并补充中文和英文说明 / 日本語コメントを保持したまま、中国語と英語の説明を追加
# - Changed runtime logs to English, Chinese, and Japanese / 将运行日志改为英文、中文、日文三语显示 / 実行ログを英語・中国語・日本語の三語表示に変更
# - Replaced the old MNIST URL that returns 404 with an equivalent Google Cloud Storage mirror / 将返回 404 的旧 MNIST 下载地址改为同格式的 Google Cloud Storage 镜像 / 404になる旧MNIST配布URLを同形式のGoogle Cloud Storageミラーへ変更
# - Added a note that pure NumPy CNN training is slow / 增加纯 NumPy CNN 训练较慢的提示注释 / 純NumPyのCNN学習が遅いことを示す注意コメントを追加
# - The core algorithm and training logic are unchanged / 未改变算法和训练处理主体 / アルゴリズムと学習処理の本体は変更していません
# Notice: this repository is organized for learning, errata review, and localization; the original code copyright belongs to the original authors and publisher / 声明：本仓库为学习、勘误和本地化整理，原始代码版权归原作者和出版社所有 / 注意: 本リポジトリは学習・正誤確認・ローカライズ整理のためのものであり、元コードの著作権は原著者および出版社に帰属します

import numpy as np
import math
import os.path
import urllib.request
import gzip
import matplotlib.pyplot as plt

# Download the MNIST dataset / 下载 MNIST 数据集 / MNISTデータセットをダウンロード
def download_mnist_dataset(url):
    filename = './' + os.path.basename(url)
    if os.path.isfile(filename):
        return

    buf = urllib.request.urlopen(url).read()
    with open(filename, mode='wb') as f:
        f.write(buf)

# Fix: the old MNIST distribution URL now returns 404, so use the Google Cloud Storage mirror that provides the same idx gzip files / 修复：旧 MNIST 发布地址当前返回 404，因此改用提供同样 idx gzip 格式的 Google Cloud Storage 镜像 / 修正: 旧MNIST配布URLが現在404になるため、同じidx gzip形式を提供するGoogle Cloud Storageミラーへ変更
BASE_URL = 'https://storage.googleapis.com/cvdf-datasets/mnist/'
filenames = [
    'train-images-idx3-ubyte.gz',
    'train-labels-idx1-ubyte.gz',
    't10k-images-idx3-ubyte.gz',
    't10k-labels-idx1-ubyte.gz'
]
[download_mnist_dataset(BASE_URL + filename) for filename in filenames]

# Load the MNIST dataset / 读取 MNIST 数据集 / MNISTデータセット読み込み
def load_file(filename, offset):
    with gzip.open('./' + filename + '.gz', 'rb') as f:
        return np.frombuffer(f.read(), np.uint8, offset=offset)

# Load the training data / 读取训练数据 / 学習データを読み込む
TX = load_file('train-images-idx3-ubyte', offset=16)
TY = load_file('train-labels-idx1-ubyte', offset=8)

def convertX(X):
    return X.reshape(-1, 1, 28, 28).astype(np.float32) / 255.0

TX = convertX(TX)

def convertY(Y):
    return np.eye(10)[Y]

TY = convertY(TY)

# Display images / 显示图像 / 画像表示
def show_images(X):
    COLUMN = 5
    ROW = (len(X) - 1) // COLUMN + 1

    fig = plt.figure()

    for i in range(len(X)):
        sub = fig.add_subplot(ROW, COLUMN, i + 1)
        sub.axis('off')
        sub.set_title('X[{}]'.format(i))
        plt.imshow(X[i][0], cmap='gray')

    plt.show()

# Display the first 10 samples / 显示前 10 个样本 / 最初の10件を表示
show_images(TX[0:10])

# (The seed is fixed to make training reproducible; it is not necessary in normal use.) / （为了使训练具有可复现性而固定随机种子；实际使用时并非必需。） / (学習に再現性をもたせるためにシードを固定しています。本来は不要です)
np.random.seed(0)

W1 = np.random.randn( 32,  1, 5, 5)   * math.sqrt(2 / ( 1 * 5 * 5))
W2 = np.random.randn( 64, 32, 5, 5)   * math.sqrt(2 / (32 * 5 * 5))
W3 = np.random.randn(200, 64 * 7 * 7) * math.sqrt(2 / (64 * 7 * 7))
W4 = np.random.randn( 10, 200)        * math.sqrt(2 / 200)
b1 = np.zeros(32)
b2 = np.zeros(64)
b3 = np.zeros(200)
b4 = np.zeros(10)

# Calculate the feature-map size after convolution / 计算卷积后的特征图尺寸 / 畳み込み後の特徴マップのサイズの計算
def output_size(input_size, filter_size, stride_size=1, padding_size=0):
    return (input_size - filter_size + 2 * padding_size) // stride_size + 1

# Convert from im format to col format / 从 im 格式转换为 col 格式 / im形式からcol形式へ変換
# -----------------------
#
# im: input images before conversion, shaped as (number of images x channels x height x width) / im：转换前图像，形状为（图像数 x 通道 x 高度 x 宽度） / im: (画像数 x チャンネル x 高さ x 幅) の形をした変換前画像
# fh: filter height / fh：滤波器高度 / fh: フィルタの高さ
# fw: filter width / fw：滤波器宽度 / fw: フィルタの幅
# s: stride / s：步幅 / s: ストライド
# p: padding / p：填充 / p: パディング
#
# Return value: matrix shaped as (feature-map spatial size x filter size) / 返回值：形状为（特征图的纵横尺寸 x 滤波器尺寸）的矩阵 / 戻り値: (特徴マップの縦横サイズ x フィルタのサイズ) の形をした行列
def im2col(im, fh, fw, s=1, p=0):
    # Calculate the feature-map size after convolution / 计算卷积后的特征图尺寸 / 畳み込み後の特徴マップのサイズの計算
    N, IC, IH, IW = im.shape
    OH, OW = output_size(IH, fh, s, p), output_size(IW, fw, s, p)

    # Zero padding / 零填充 / ゼロパディング
    if p > 0:
        im = np.pad(im, [(0,0), (0,0), (p,p), (p,p)], mode='constant')

    # Copy from im format to col format / 从 im 格式复制到 col 格式 / im形式からcol形式へコピー
    col = np.zeros([N, fh * fw, IC, OH, OW])
    for h in range(fh):
        for w in range(fw):
            col[:, h*fw+w] = im[:, :, h:h+(OH*s):s, w:w+(OW*s):s]

    return col.transpose(0, 3, 4, 2, 1).reshape(N * OH * OW, IC * fh * fw)

# Convolution / 卷积 / 畳み込み
def convolve(X, W, b, s=1, p=0):
    # Calculate the feature-map size after convolution / 计算卷积后的特征图尺寸 / 畳み込み後の特徴マップのサイズの計算
    N, IC, IH, IW = X.shape
    K, KC, FH, FW = W.shape
    OH, OW = output_size(IH, FH, s, p), output_size(IW, FW, s, p)

    # Reshape X and W so the computation can be done as a matrix product / 变形 X 和 W，以便用矩阵乘法计算 / 行列積で計算できるようにXとWを変形
    X = im2col(X, FH, FW, s, p)
    W = W.reshape(K, KC * FH * FW).T

    # Calculate the convolution / 计算卷积 / 畳み込みの計算
    Z = np.dot(X, W) + b

    # Restore the layout to number of images x channels x height x width / 恢复为图像数 x 通道 x 高度 x 宽度的排列 / 画像数 x チャンネル x 高さ x 幅の並びに戻す
    return Z.reshape(N, OH, OW, K).transpose(0, 3, 1, 2)

# ReLU function / ReLU 函数 / ReLU関数
def relu(X):
    return np.maximum(0, X)

# Max Pooling
def max_pooling(X, fh, fw, s):
    # Calculate the feature-map size after convolution / 计算卷积后的特征图尺寸 / 畳み込み後の特徴マップのサイズの計算
    N, IC, IH, IW = X.shape
    OH, OW = output_size(IH, fh, s), output_size(IW, fw, s)

    # Change the shape so maximum values are easier to select / 调整形状，使最大值更容易选择 / 最大値を選びやすいように形を変更
    X = im2col(X, fh, fw, s).reshape(N * OH * OW * IC, fh * fw)

    # Calculate maximum values and their indices / 计算最大值及其索引 / 最大値とそのインデックスを計算
    P  = X.max(axis=1)
    PI = X.argmax(axis=1)

    return P.reshape(N, OH, OW, IC).transpose(0, 3, 1, 2), PI

# Softmax function / Softmax 函数 / Softmax関数
def softmax(X):
    # Subtract the maximum from each element to prevent overflow when computing exp / 从各元素中减去最大值，防止计算 exp 时溢出 / 最大値を各要素から引いてexpの計算によるオーバーフローを防ぐ
    N = X.shape[0]
    X = X - X.max(axis=1).reshape(N, -1)

    # Calculate the softmax function / 计算 Softmax 函数 / Softmax関数の計算
    return np.exp(X) / np.exp(X).sum(axis=1).reshape(N, -1)

# Forward propagation / 前向传播 / 順伝播
def forward(X0):
    # Convolution layer 1 / 卷积层 1 / 畳み込み層1
    Z1 = convolve(X0, W1, b1, s=1, p=2)
    A1 = relu(Z1)
    X1, PI1 = max_pooling(A1, fh=2, fw=2, s=2)

    # Convolution layer 2 / 卷积层 2 / 畳み込み層2
    Z2 = convolve(X1, W2, b2, s=1, p=2)
    A2 = relu(Z2)
    X2, PI2 = max_pooling(A2, fh=2, fw=2, s=2)

    # Flatten into one column / 展开为一列 / 1列に展開
    N = X2.shape[0]
    X2 = X2.reshape(N, -1)

    # Fully connected layer / 全连接层 / 全結合層
    Z3 = np.dot(X2, W3.T) + b3
    X3 = relu(Z3)

    # Output layer / 输出层 / 出力層
    Z4 = np.dot(X3, W4.T) + b4
    X4 = softmax(Z4)

    return Z1, X1, PI1, Z2, X2, PI2, Z3, X3, X4

# Derivative of ReLU / ReLU 的导数 / ReLUの微分
def drelu(x):
    return np.where(x > 0, 1, 0)

# Output-layer delta / 输出层的 delta / 出力層のデルタ
def delta_output(T, Y):
    return -T + Y

# Hidden-layer delta / 隐藏层的 delta / 隠れ層のデルタ
def delta_hidden(Z, D, W):
    return drelu(Z) * np.dot(D, W)

# Convert from col format to im format / 从 col 格式转换为 im 格式 / col形式からim形式へ変換
# -----------------------
#
# col: data in col format / col：col 格式的数据 / col: col形式のデータ
# im_shape: specifies the size after restoring to im format, (number of images x channels x height x width) / im_shape：指定还原为 im 格式时的（图像数 x 通道 x 高度 x 宽度）尺寸 / im_shape: im形式に戻した時の (画像数 x チャンネル x 高さ x 幅) のサイズを指定
# fh: filter height / fh：滤波器高度 / fh: フィルタの高さ
# fw: filter width / fw：滤波器宽度 / fw: フィルタの幅
# s: stride / s：步幅 / s: ストライド
# p: padding / p：填充 / p: パディング
#
# Return value: matrix shaped as the size specified by im_shape / 返回值：形状为 im_shape 所指定尺寸的矩阵 / 戻り値: im_shapeに指定したサイズの形をした行列
def col2im(col, im_shape, fh, fw, s=1, p=0):
    # Spatial size of the feature map after convolution / 卷积后特征图的纵横尺寸 / 畳み込み後の特徴マップの縦横サイズ
    N, IC, IH, IW = im_shape
    OH, OW = output_size(IH, fh, s, p), output_size(IW, fw, s, p)

    # Allocate memory for im format while accounting for stride and padding / 考虑步幅和填充，为 im 格式分配内存 / ストライドとパディングを考慮してim形式用にメモリを確保
    im = np.zeros([N, IC, IH + 2 * p + s - 1, IW + 2 * p + s - 1])

    # Restore from col format to im format; add overlapping elements / 从 col 格式还原为 im 格式；重叠元素相加 / col形式からim形式へ戻す。重複した要素は足す
    col = col.reshape(N, OH, OW, IC, fh * fw).transpose(0, 4, 3, 1, 2)
    for h in range(fh):
        for w in range(fw):
            im[:, :, h:h+(OH*s):s, w:w+(OW*s):s] += col[:, h*fw+w]

    # The padding part is unnecessary, so trim it and return / 填充部分不需要，因此裁剪后返回 / パディング部分は不要なので切り捨てて返す
    return im[:, :, p:IH+p, p:IW+p]

# Convolution-layer delta / 卷积层的 delta / 畳み込み層のデルタ
def delta_conv(P, D, W, s, p):
    N, DC, DH, DW = D.shape
    K, KC, FH, FW = W.shape

    # Reshape the matrices appropriately to create col format / 适当变形矩阵以生成 col 格式 / 行列を適切に変形してcol形式を作る
    D = D.transpose(0, 2, 3, 1).reshape(N * DH * DW, DC)
    W = W.reshape(K, KC * FH * FW)
    col_D = np.dot(D, W)

    # Restore from col format to im format and calculate the delta / 从 col 格式还原为 im 格式并计算 delta / col形式からim形式に戻してデルタを計算
    return drelu(P) * col2im(col_D, P.shape, FH, FW, s, p)

# Backpropagation for max pooling / MaxPooling 的反向传播 / MaxPoolingの逆伝播
def backward_max_pooling(im_shape, PI, D, fh, fw, s):
    N, C, H, W = im_shape
    col_D = np.zeros(N * C * H * W).reshape(-1, fh * fw)
    col_D[np.arange(PI.size), PI] = D.flatten()
    return col2im(col_D, im_shape, fh, fw, s)

# Backpropagation / 反向传播 / 逆伝播
def backward(Y, X4, Z3, X2, PI2, Z2, X1, PI1, Z1):
    D4 = delta_output(Y, X4)
    D3 = delta_hidden(Z3, D4, W4)

    D2 = delta_hidden(X2, D3, W3)
    D2 = backward_max_pooling(Z2.shape, PI2, D2, fh=2, fw=2, s=2)

    D1 = delta_conv(X1, D2, W2, s=1, p=2)
    D1 = backward_max_pooling(Z1.shape, PI1, D1, fh=2, fw=2, s=2)

    return D4, D3, D2, D1

# Derivative of the objective function with respect to weights / 目标函数对权重的导数 / 目的関数の重みでの微分
def dweight(D, X):
    return np.dot(D.T, X)

# Derivative of the objective function with respect to biases / 目标函数对偏置的导数 / 目的関数のバイアスでの微分
def dbias(D):
    return D.sum(axis=0)

# Derivative of the objective function with respect to filter weights / 目标函数对滤波器权重的导数 / 目的関数のフィルタ重みでの微分
def dfilter_weight(X, D, weight_shape):
    K, KC, FH, FW = weight_shape
    N, DC, DH, DW = D.shape

    D = D.transpose(1, 0, 2, 3).reshape(DC, N * DH * DW)
    col_X = im2col(X, FH, FW, 1, 2)
    return np.dot(D, col_X).reshape(K, KC, FH, FW)

# Derivative of the objective function with respect to filter biases / 目标函数对滤波器偏置的导数 / 目的関数のフィルタバイアスでの微分
def dfilter_bias(D):
    N, C, H, W = D.shape
    return D.transpose(1, 0, 2, 3).reshape(C, N * H * W).sum(axis=1)

# Learning rate / 学习率 / 学習率
ETA = 1e-4

# Parameter update / 参数更新 / パラメータ更新
def update_parameters(D4, X3, D3, X2, D2, X1, D1, X0):
    global W4, W3, W2, W1, b4, b3, b2, b1

    W4 = W4 - ETA * dweight(D4, X3)
    W3 = W3 - ETA * dweight(D3, X2)
    W2 = W2 - ETA * dfilter_weight(X1, D2, W2.shape)
    W1 = W1 - ETA * dfilter_weight(X0, D1, W1.shape)

    b4 = b4 - ETA * dbias(D4)
    b3 = b3 - ETA * dbias(D3)
    b2 = b2 - ETA * dfilter_bias(D2)
    b1 = b1 - ETA * dfilter_bias(D1)

# Training / 训练 / 学習
def train(X0, Y):
    Z1, X1, PI1, Z2, X2, PI2, Z3, X3, X4 = forward(X0)

    D4, D3, D2, D1 = backward(Y, X4, Z3, X2, PI2, Z2, X1, PI1, Z1)

    update_parameters(D4, X3, D3, X2, D2, X1, D1, X0)

# Number of epochs / 轮数 / エポック数
EPOCH = 5

# Prediction / 预测 / 予測
def predict(X):
    return forward(X)[-1]

# Cross-entropy function / 交叉熵函数 / クロスエントロピー関数
def E(T, X):
    return -(T * np.log(predict(X) + 1e-5)).sum()

# Mini-batch size / 小批量大小 / ミニバッチ数
BATCH = 100

# Note: this CNN computes convolution and backpropagation with pure NumPy instead of a GPU or deep learning framework, so training can be quite slow / 注意：这个 CNN 不使用 GPU 或深度学习框架，而是用纯 NumPy 计算卷积和反向传播，因此训练会很慢 / 注意: このCNNはGPUや深層学習フレームワークを使わず純粋なNumPyで畳み込みと逆伝播を計算するため、学習にかなり時間がかかります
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
        if i % 10 == 0:
            error = E(Y, X0)
            log = 'error / 误差 / 誤差: {:8.4f} (epoch {:2d} batch {:3d} / 第{:2d}轮第{:3d}批 / {:2d}エポック {:3d}バッチ目)'
            print(log.format(error, epoch, i, epoch, i, epoch, i))

testX = load_file('t10k-images-idx3-ubyte', offset=16)
testX = convertX(testX)

# Display the first 10 samples of the test data / 显示测试数据的前 10 个样本 / テストデータの最初の10件を表示
show_images(testX[0:10])

# Classification / 分类 / 分類
def classify(X):
    return np.argmax(predict(X), axis=1)

classify(testX[0:10])
