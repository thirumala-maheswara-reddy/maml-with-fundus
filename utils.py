""" Utility functions. """
import numpy as np
import os
import random
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
from tensorflow.python.platform import flags

FLAGS = flags.FLAGS

def get_images(paths, labels, nb_samples=None, shuffle=True):
    if nb_samples is not None:
        sampler = lambda x: random.sample(x, nb_samples)
    else:
        sampler = lambda x: x
    images = [(i, os.path.join(path, image)) \
        for i, path in zip(labels, paths) \
        for image in sampler(os.listdir(path))]
    if shuffle:
        random.shuffle(images)
    return images

def conv_block(inp, cweight, bweight, reuse, scope, activation=tf.nn.relu, max_pool_pad='VALID', residual=False):
    stride, no_stride = [1,2,2,1], [1,1,1,1]

    if FLAGS.max_pool:
        conv_output = tf.nn.conv2d(inp, cweight, no_stride, 'SAME') + bweight
    else:
        conv_output = tf.nn.conv2d(inp, cweight, stride, 'SAME') + bweight
    normed = normalize(conv_output, activation, reuse, scope)
    if FLAGS.max_pool:
        normed = tf.nn.max_pool(normed, stride, stride, max_pool_pad)
    return normed

def _batch_norm(inp, activation, reuse, scope):
    with tf.variable_scope(scope, reuse=reuse):
        channels = inp.get_shape().as_list()[-1]
        if channels is None:
            raise ValueError('Channel dimension must be known for batch norm')
        offset = tf.get_variable('offset', [channels], initializer=tf.zeros_initializer())
        scale = tf.get_variable('scale', [channels], initializer=tf.ones_initializer())
        axes = list(range(len(inp.get_shape())-1))
        mean, variance = tf.nn.moments(inp, axes=axes, keepdims=False)
        normed = tf.nn.batch_normalization(inp, mean, variance, offset, scale, 1e-5)
        if activation is not None:
            normed = activation(normed)
        return normed

def _layer_norm(inp, activation, reuse, scope):
    with tf.variable_scope(scope, reuse=reuse):
        channels = inp.get_shape().as_list()[-1]
        if channels is None:
            raise ValueError('Channel dimension must be known for layer norm')
        offset = tf.get_variable('offset', [channels], initializer=tf.zeros_initializer())
        scale = tf.get_variable('scale', [channels], initializer=tf.ones_initializer())
        mean, variance = tf.nn.moments(inp, axes=[-1], keepdims=True)
        normed = (inp - mean) * tf.math.rsqrt(variance + 1e-5)
        normed = normed * scale + offset
        if activation is not None:
            normed = activation(normed)
        return normed

def _instance_norm(inp, activation, reuse, scope):
    with tf.variable_scope(scope, reuse=reuse):
        channels = inp.get_shape().as_list()[-1]
        if channels is None:
            raise ValueError('Channel dimension must be known for instance norm')
        offset = tf.get_variable('offset', [channels], initializer=tf.zeros_initializer())
        scale = tf.get_variable('scale', [channels], initializer=tf.ones_initializer())
        axes = [1, 2]
        mean, variance = tf.nn.moments(inp, axes=axes, keepdims=True)
        normed = (inp - mean) * tf.math.rsqrt(variance + 1e-5)
        normed = normed * scale + offset
        if activation is not None:
            normed = activation(normed)
        return normed

def apply_mixstyle(x, p=0.5, alpha=0.1, eps=1e-6):
    def mixstyle_op(x):
        batch_size = tf.shape(x)[0]
        
        mu, var = tf.nn.moments(x, axes=[1, 2], keepdims=True)
        sig = tf.sqrt(var + eps)
        
        perm = tf.random.shuffle(tf.range(batch_size))
        mu2 = tf.gather(mu, perm)
        sig2 = tf.gather(sig, perm)
        
        dist = tf.distributions.Beta(alpha, alpha)
        lmda = dist.sample([batch_size, 1, 1, 1])
        
        mu_mix = lmda * mu + (1 - lmda) * mu2
        sig_mix = lmda * sig + (1 - lmda) * sig2
        
        x_norm = (x - mu) / sig
        x_mix = x_norm * sig_mix + mu_mix
        return x_mix

    return tf.cond(tf.random_uniform([], 0, 1) < p, lambda: mixstyle_op(x), lambda: x)

def se_block(input_feature, ratio=8, reuse=False, scope='se_block'):
    with tf.variable_scope(scope, reuse=reuse):
        channel = input_feature.get_shape()[-1]
        squeeze = tf.reduce_mean(input_feature, axis=[1, 2], keepdims=True)
        
        w1 = tf.get_variable('w1', [1, 1, channel, channel // ratio], initializer=tf.glorot_uniform_initializer())
        b1 = tf.get_variable('b1', [channel // ratio], initializer=tf.zeros_initializer())
        
        excitation = tf.nn.conv2d(squeeze, w1, strides=[1,1,1,1], padding='SAME') + b1
        excitation = tf.nn.relu(excitation)
        
        w2 = tf.get_variable('w2', [1, 1, channel // ratio, channel], initializer=tf.glorot_uniform_initializer())
        b2 = tf.get_variable('b2', [channel], initializer=tf.zeros_initializer())
        
        excitation = tf.nn.conv2d(excitation, w2, strides=[1,1,1,1], padding='SAME') + b2
        excitation = tf.nn.sigmoid(excitation)
        
        scale = input_feature * excitation
        return scale

def normalize(inp, activation, reuse, scope):
    if FLAGS.norm == 'batch_norm':
        return _batch_norm(inp, activation, reuse, scope)
    elif FLAGS.norm == 'layer_norm':
        return _layer_norm(inp, activation, reuse, scope)
    elif FLAGS.norm == 'instance_norm':
        return _instance_norm(inp, activation, reuse, scope)
    elif FLAGS.norm == 'None':
        if activation is not None:
            return activation(inp)
        else:
            return inp

def mse(pred, label):
    pred = tf.reshape(pred, [-1])
    label = tf.reshape(label, [-1])
    return tf.reduce_mean(tf.square(pred-label))

def xent(pred, label):
    return tf.nn.softmax_cross_entropy_with_logits(logits=pred, labels=label) / FLAGS.update_batch_size
