import os
os.environ["KERAS_BACKEND"] = "tensorflow"
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2"  # Sélectionnez le GPU numéro 0
from keras.models import Model
from keras.layers import Activation, Dense, BatchNormalization, Dropout, Conv2D, Conv2DTranspose, MaxPooling2D, UpSampling2D, Input, Reshape
import keras.backend as K
from keras.optimizers import Nadam, Adam, SGD
#import keras_contrib.losses.jaccard
import tensorflow as tf
import numpy as np
import glob
from PIL import Image
import matplotlib.pyplot as plt
import re

numbers = re.compile(r'(\d+)')
def numericalSort(value: str) -> list:
    parts = numbers.split(value)
    parts[1::2] = map(int, parts[1::2])
    return parts

# Initializing all the images into 4d arrays.
filelist_trainx = sorted(glob.glob('Train/Train_wseg/*.jpg'), key=numericalSort)
X_train = np.array([np.array(Image.open(fname)) for fname in filelist_trainx])

filelist_trainy = sorted(glob.glob('Train/Train_segresize/*.png'), key=numericalSort)
Y_train = np.array([np.array(Image.open(fname)) for fname in filelist_trainy])

filelist_testx = sorted(glob.glob('Test/Test_wseg/*.jpg'), key=numericalSort)
X_test = np.array([np.array(Image.open(fname)) for fname in filelist_testx])

filelist_testy = sorted(glob.glob('Test/Test_segresize/*.png'), key=numericalSort)
Y_test = np.array([np.array(Image.open(fname)) for fname in filelist_testy])

filelist_valx = sorted(glob.glob('Test/Test_wseg/*.jpg'), key=numericalSort)
X_val = np.array([np.array(Image.open(fname)) for fname in filelist_valx])

filelist_valy = sorted(glob.glob('Test/Test_segresize/*.png'), key=numericalSort)
Y_val = np.array([np.array(Image.open(fname)) for fname in filelist_valy])

print(f'X_train shape: {X_train.shape}')
print(f'Y_train shape: {Y_train.shape}')
print(f'X_test shape: {X_test.shape}')
print(f'Y_test shape: {Y_test.shape}')
print(f'X_val shape: {X_val.shape}')
print(f'Y_val shape: {Y_val.shape}')

index = 99
plt.imshow(Y_val[index])
print(f"y = {np.squeeze(Y_val[:, index])}")

def UnPooling2x2ZeroFilled(x: tf.Tensor) -> tf.Tensor:
    out = tf.concat([x, tf.zeros_like(x)], 3)
    out = tf.concat([out, tf.zeros_like(out)], 2)
    sh = x.get_shape().as_list()
    if None not in sh[1:]:
        out_size = [-1, sh[1] * 2, sh[2] * 2, sh[3]]
        return tf.reshape(out, out_size)
    else:
        shv = tf.shape(x)
        ret = tf.reshape(out, tf.stack([-1, shv[1] * 2, shv[2] * 2, sh[3]]))
        return ret

def jaccard_distance(y_true: tf.Tensor, y_pred: tf.Tensor, smooth: int = 100) -> tf.Tensor:
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    intersection = K.sum(K.abs(y_true * y_pred), axis=-1)
    sum_ = K.sum(K.square(y_true), axis=-1) + K.sum(K.square(y_pred), axis=-1)
    jac = (intersection + smooth) / (sum_ - intersection + smooth)
    return 1 - jac

def iou(y_true: tf.Tensor, y_pred: tf.Tensor, smooth: int = 100) -> tf.Tensor:
    y_true = tf.cast(y_true, tf.float32)
    intersection = K.sum(K.abs(y_true * y_pred), axis=-1)
    sum_ = K.sum(K.square(y_true), axis=-1) + K.sum(K.square(y_pred), axis=-1)
    jac = (intersection + smooth) / (sum_ - intersection + smooth)
    return jac

# Pipe Line
Y_train = Y_train[:, :, :, 0]
Y_test = Y_test[:, :, :, 0]
Y_val = Y_val[:, :, :, 0]

x_train, y_train = X_train, Y_train
x_test, y_test = X_test, Y_test
x_val, y_val = X_val, Y_val

def model_seg() -> None:
    # Convolution Layers (BatchNorm after non-linear activation)
    img_input = Input(shape=(512, 512, 3))
    x = Conv2D(16, (3, 3), padding='same', name='conv1')(img_input)
    x = BatchNormalization(name='bn1')(x)
    x = Activation('relu')(x)
    x = Conv2D(32, (3, 3), padding='same', name='conv2')(x)
    x = BatchNormalization(name='bn2')(x)
    x = Activation('relu')(x)
    x = MaxPooling2D()(x)
    x = Conv2D(64, (3, 3), padding='same', name='conv3')(x)
    x = BatchNormalization(name='bn3')(x)
    x = Activation('relu')(x)
    x = Conv2D(64, (3, 3), padding='same', name='conv4')(x)
    x = BatchNormalization(name='bn4')(x)
    x = Activation('relu')(x)
    x = MaxPooling2D()(x)
    x = Conv2D(128, (3, 3), padding='same', name='conv5')(x)
    x = BatchNormalization(name='bn5')(x)
    x = Activation('relu')(x)
    x = Conv2D(128, (4, 4), padding='same', name='conv6')(x)
    x = BatchNormalization(name='bn6')(x)
    x = Activation('relu')(x)
    x = MaxPooling2D()(x)
    x = Conv2D(256, (3, 3), padding='same', name='conv7')(x)
    x = BatchNormalization(name='bn7')(x)
    x = Dropout(0.5)(x)
    x = Activation('relu')(x)
    x = Conv2D(256, (3, 3), padding='same', name='conv8')(x)
    x = BatchNormalization(name='bn8')(x)
    x = Activation('relu')(x)
    x = MaxPooling2D()(x)
    x = Conv2D(512, (3, 3), padding='same', name='conv9')(x)
    x = BatchNormalization(name='bn9')(x)
    x = Activation('relu')(x)
    x = Dense(1024, activation='relu', name='fc1')(x)
    x = Dense(1024, activation='relu', name='fc2')(x)
    # Deconvolution Layers (BatchNorm after non-linear activation)
    x = Conv2DTranspose(256, (3, 3), padding='same', name='deconv1')(x)
    x = BatchNormalization(name='bn19')(x)
    x = Activation('relu')(x)
    x = UpSampling2D()(x)
    x = Conv2DTranspose(256, (3, 3), padding='same', name='deconv2')(x)
    x = BatchNormalization(name='bn12')(x)
    x = Activation('relu')(x)
    x = Conv2DTranspose(128, (3, 3), padding='same', name='deconv3')(x)
    x = BatchNormalization(name='bn13')(x)
    x = Activation('relu')(x)
    x = UpSampling2D()(x)
    x = Conv2DTranspose(128, (4, 4), padding='same', name='deconv4')(x)
    x = BatchNormalization(name='bn14')(x)
    x = Activation('relu')(x)
    x = Conv2DTranspose(128, (3, 3), padding='same', name='deconv5')(x)
    x = BatchNormalization(name='bn15')(x)
    x = Activation('relu')(x)
    x = UpSampling2D()(x)
    x = Conv2DTranspose(64, (3, 3), padding='same', name='deconv6')(x)
    x = BatchNormalization(name='bn16')(x)
    x = Activation('relu')(x)
    x = Conv2DTranspose(32, (3, 3), padding='same', name='deconv7')(x)
    x = BatchNormalization(name='bn20')(x)
    x = Activation('relu')(x)
    x = UpSampling2D()(x)
    x = Conv2DTranspose(16, (3, 3), padding='same', name='deconv8')(x)
    x = BatchNormalization(name='bn17')(x)
    x = Dropout(0.5)(x)
    x = Activation('relu')(x)
    x = Conv2DTranspose(1, (3, 3), padding='same', name='deconv9')(x)
    x = BatchNormalization(name='bn18')(x)
    x = Activation('sigmoid')(x)
    pred = Reshape((512, 512))(x)
    model = Model(inputs=img_input, outputs=pred)
    model.compile(optimizer=Adam(learning_rate=0.003), loss=[jaccard_distance], metrics=[iou])
    hist = model.fit(x_train, y_train, epochs=10, batch_size=16, validation_data=(x_test, y_test), verbose=1)
    model.save("model.h5")
    accuracy = model.evaluate(x=x_test, y=y_test, batch_size=16)
    print(f"Accuracy: {accuracy[1]}")

def main():
    model_seg()

if __name__ == "__main__":
    main()


