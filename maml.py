from __future__ import print_function
import numpy as np
import sys
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
try:
    import special_grads
except KeyError as e:
    print('WARN: Cannot define MaxPoolGrad, likely already defined for this version of tensorflow: %s' % e,
          file=sys.stderr)

from tensorflow.python.platform import flags
from utils import mse, xent, conv_block, normalize, apply_mixstyle

FLAGS = flags.FLAGS

class MAML:
    def __init__(self, dim_input=1, dim_output=1, test_num_updates=5):
        self.dim_input = dim_input
        self.dim_output = dim_output
        self.update_lr = FLAGS.update_lr
        self.meta_lr = tf.placeholder_with_default(FLAGS.meta_lr, ())
        self.classification = False
        self.test_num_updates = test_num_updates
        if FLAGS.datasource == 'sinusoid':
            self.dim_hidden = [40, 40]
            self.loss_func = mse
            self.forward = self.forward_fc
            self.construct_weights = self.construct_fc_weights
        elif FLAGS.datasource == 'omniglot' or FLAGS.datasource == 'miniimagenet':
            self.loss_func = xent
            self.classification = True
            if FLAGS.conv:
                self.dim_hidden = FLAGS.num_filters
                if FLAGS.resnet:
                    self.forward = self.forward_resnet
                    self.construct_weights = self.construct_resnet_weights
                else:
                    self.forward = self.forward_conv
                    self.construct_weights = self.construct_conv_weights
            else:
                self.dim_hidden = [256, 128, 64, 64]
                self.forward=self.forward_fc
                self.construct_weights = self.construct_fc_weights
            if FLAGS.datasource == 'miniimagenet':
                self.channels = 3
            else:
                self.channels = 1
            self.img_size = int(np.sqrt(self.dim_input/self.channels))
        else:
            raise ValueError('Unrecognized data source.')

    def _confusion_matrix(self, labels, preds):
        labels = tf.reshape(labels, [-1])
        preds = tf.reshape(preds, [-1])
        return tf.math.confusion_matrix(labels, preds, num_classes=self.dim_output, dtype=tf.float32)

    def _accuracy(self, logits, labels):
        predictions = tf.argmax(tf.nn.softmax(logits), axis=1)
        targets = tf.argmax(labels, axis=1)
        return tf.reduce_mean(tf.cast(tf.equal(predictions, targets), tf.float32))

    def construct_model(self, input_tensors=None, prefix='metatrain_'):
        if input_tensors is None:
            self.inputa = tf.placeholder(tf.float32)
            self.inputb = tf.placeholder(tf.float32)
            self.labela = tf.placeholder(tf.float32)
            self.labelb = tf.placeholder(tf.float32)
        else:
            self.inputa = input_tensors['inputa']
            self.inputb = input_tensors['inputb']
            self.labela = input_tensors['labela']
            self.labelb = input_tensors['labelb']

        with tf.variable_scope('model', reuse=None) as training_scope:
            if 'weights' in dir(self):
                training_scope.reuse_variables()
                weights = self.weights
            else:
                self.weights = weights = self.construct_weights()

            lossesa, outputas, lossesb, outputbs = [], [], [], []
            accuraciesa, accuraciesb = [], []
            num_updates = max(self.test_num_updates, FLAGS.num_updates)
            outputbs = [[]]*num_updates
            lossesb = [[]]*num_updates
            accuraciesb = [[]]*num_updates

            is_training = 'train' in prefix

            def task_metalearn(inp, reuse=True):
                inputa, inputb, labela, labelb = inp
                task_outputbs, task_lossesb = [], []

                if self.classification:
                    task_accuraciesb = []

                task_outputa = self.forward(inputa, weights, reuse=reuse, training=is_training)
                task_lossa = self.loss_func(task_outputa, labela)

                if FLAGS.anil:
                    head_keys = [k for k in weights.keys() if 'w5' in k or 'b5' in k]
                    head_weights_list = [weights[k] for k in head_keys]
                    grads = tf.gradients(task_lossa, head_weights_list)
                    if FLAGS.stop_grad:
                        grads = [tf.stop_gradient(grad) for grad in grads]
                    gradients = dict(zip(head_keys, grads))
                    fast_weights = weights.copy()
                    for key in head_keys:
                        fast_weights[key] = weights[key] - self.update_lr * gradients[key]
                else:
                    grads = tf.gradients(task_lossa, list(weights.values()))
                    if FLAGS.stop_grad:
                        grads = [tf.stop_gradient(grad) for grad in grads]
                    gradients = dict(zip(weights.keys(), grads))
                    fast_weights = dict(zip(weights.keys(), [weights[key] - self.update_lr*gradients[key] for key in weights.keys()]))

                output = self.forward(inputb, fast_weights, reuse=True, training=is_training)
                task_outputbs.append(output)
                task_lossesb.append(self.loss_func(output, labelb))

                for j in range(num_updates - 1):
                    loss = self.loss_func(self.forward(inputa, fast_weights, reuse=True, training=is_training), labela)
                    
                    if FLAGS.anil:
                        head_keys = [k for k in fast_weights.keys() if 'w5' in k or 'b5' in k]
                        head_weights_list = [fast_weights[k] for k in head_keys]
                        grads = tf.gradients(loss, head_weights_list)
                        if FLAGS.stop_grad:
                            grads = [tf.stop_gradient(grad) for grad in grads]
                        gradients = dict(zip(head_keys, grads))
                        new_fast_weights = fast_weights.copy()
                        for key in head_keys:
                            new_fast_weights[key] = fast_weights[key] - self.update_lr * gradients[key]
                        fast_weights = new_fast_weights
                    else:
                        grads = tf.gradients(loss, list(fast_weights.values()))
                        if FLAGS.stop_grad:
                            grads = [tf.stop_gradient(grad) for grad in grads]
                        gradients = dict(zip(fast_weights.keys(), grads))
                        fast_weights = dict(zip(fast_weights.keys(), [fast_weights[key] - self.update_lr*gradients[key] for key in fast_weights.keys()]))
                    
                    output = self.forward(inputb, fast_weights, reuse=True, training=is_training)
                    task_outputbs.append(output)
                    task_lossesb.append(self.loss_func(output, labelb))

                task_output = [task_outputa, task_outputbs, task_lossa, task_lossesb]

                if self.classification:
                    task_accuracya = self._accuracy(task_outputa, labela)
                    for j in range(num_updates):
                        task_accuraciesb.append(self._accuracy(task_outputbs[j], labelb))
                    task_output.extend([task_accuracya, task_accuraciesb])

                return task_output

            if FLAGS.norm != 'None':
                unused = task_metalearn((self.inputa[0], self.inputb[0], self.labela[0], self.labelb[0]), False)

            inputa_list = tf.unstack(self.inputa, axis=0, num=FLAGS.meta_batch_size)
            inputb_list = tf.unstack(self.inputb, axis=0, num=FLAGS.meta_batch_size)
            labela_list = tf.unstack(self.labela, axis=0, num=FLAGS.meta_batch_size)
            labelb_list = tf.unstack(self.labelb, axis=0, num=FLAGS.meta_batch_size)
            
            results = []
            for i in range(FLAGS.meta_batch_size):
                results.append(task_metalearn((inputa_list[i], inputb_list[i], labela_list[i], labelb_list[i])))

            outputas = tf.stack([r[0] for r in results])
            outputbs = [tf.stack([r[1][j] for r in results]) for j in range(num_updates)]
            lossesa = tf.stack([r[2] for r in results])
            lossesb = [tf.stack([r[3][j] for r in results]) for j in range(num_updates)]
            
            if self.classification:
                accuraciesa = tf.stack([r[4] for r in results])
                accuraciesb = [tf.stack([r[5][j] for r in results]) for j in range(num_updates)]
            
            if self.classification:
                labela_classes = tf.argmax(self.labela, axis=2)
                labelb_classes = tf.argmax(self.labelb, axis=2)
                preupdate_preds = tf.argmax(tf.nn.softmax(outputas), axis=2)
                postupdate_preds = [tf.argmax(tf.nn.softmax(outputbs[j]), axis=2) for j in range(num_updates)]
                confusion_pre = self._confusion_matrix(labela_classes, preupdate_preds)
                confusion_posts = [self._confusion_matrix(labelb_classes, postupdate_preds[j]) for j in range(num_updates)]
                prefix_clean = prefix.rstrip('_')
                setattr(self, prefix_clean + '_confusion_pre', confusion_pre)
                setattr(self, prefix_clean + '_confusions_post', confusion_posts)

        meta_batch_size = tf.cast(FLAGS.meta_batch_size, tf.float32)
        if 'train' in prefix:
            self.total_loss1 = total_loss1 = tf.reduce_sum(lossesa) / meta_batch_size
            self.total_losses2 = total_losses2 = [tf.reduce_sum(lossesb[j]) / meta_batch_size for j in range(num_updates)]
            self.outputas, self.outputbs = outputas, outputbs
            if self.classification:
                self.total_accuracy1 = total_accuracy1 = tf.reduce_sum(accuraciesa) / meta_batch_size
                self.total_accuracies2 = total_accuracies2 = [tf.reduce_sum(accuraciesb[j]) / meta_batch_size for j in range(num_updates)]
            self.pretrain_op = tf.train.AdamOptimizer(self.meta_lr).minimize(total_loss1)

            if FLAGS.metatrain_iterations > 0:
                optimizer = tf.train.AdamOptimizer(self.meta_lr)
                self.gvs = gvs = optimizer.compute_gradients(self.total_losses2[FLAGS.num_updates-1])
                if FLAGS.datasource == 'miniimagenet':
                    gvs = [(tf.clip_by_value(grad, -10, 10), var) for grad, var in gvs]
                self.metatrain_op = optimizer.apply_gradients(gvs)
        else:
            self.metaval_total_loss1 = total_loss1 = tf.reduce_sum(lossesa) / meta_batch_size
            self.metaval_total_losses2 = total_losses2 = [tf.reduce_sum(lossesb[j]) / meta_batch_size for j in range(num_updates)]
            if self.classification:
                self.metaval_total_accuracy1 = total_accuracy1 = tf.reduce_sum(accuraciesa) / meta_batch_size
                self.metaval_total_accuracies2 = total_accuracies2 =[tf.reduce_sum(accuraciesb[j]) / meta_batch_size for j in range(num_updates)]
            
            self.metaval_outputbs = outputbs

        tf.summary.scalar(prefix+'Pre-update loss', total_loss1)
        if self.classification:
            tf.summary.scalar(prefix+'Pre-update accuracy', total_accuracy1)

        for j in range(num_updates):
            tf.summary.scalar(prefix+'Post-update loss, step ' + str(j+1), total_losses2[j])
            if self.classification:
                tf.summary.scalar(prefix+'Post-update accuracy, step ' + str(j+1), total_accuracies2[j])

    def construct_fc_weights(self):
        weights = {}
        weights['w1'] = tf.Variable(tf.random.truncated_normal([self.dim_input, self.dim_hidden[0]], stddev=0.01))
        weights['b1'] = tf.Variable(tf.zeros([self.dim_hidden[0]]))
        for i in range(1,len(self.dim_hidden)):
            weights['w'+str(i+1)] = tf.Variable(tf.random.truncated_normal([self.dim_hidden[i-1], self.dim_hidden[i]], stddev=0.01))
            weights['b'+str(i+1)] = tf.Variable(tf.zeros([self.dim_hidden[i]]))
        weights['w'+str(len(self.dim_hidden)+1)] = tf.Variable(tf.random.truncated_normal([self.dim_hidden[-1], self.dim_output], stddev=0.01))
        weights['b'+str(len(self.dim_hidden)+1)] = tf.Variable(tf.zeros([self.dim_output]))
        return weights

    def apply_se(self, inp, weights, block_idx):
        w1 = weights['se_w1_'+str(block_idx)]
        b1 = weights['se_b1_'+str(block_idx)]
        w2 = weights['se_w2_'+str(block_idx)]
        b2 = weights['se_b2_'+str(block_idx)]
        
        squeeze = tf.reduce_mean(inp, axis=[1, 2], keepdims=True)
        
        excitation = tf.nn.conv2d(squeeze, w1, strides=[1,1,1,1], padding='SAME') + b1
        excitation = tf.nn.relu(excitation)
        
        excitation = tf.nn.conv2d(excitation, w2, strides=[1,1,1,1], padding='SAME') + b2
        excitation = tf.nn.sigmoid(excitation)
        
        return inp * excitation

    def construct_conv_weights(self):
        weights = {}

        dtype = tf.float32
        conv_initializer = tf.compat.v1.keras.initializers.glorot_uniform()
        fc_initializer = tf.compat.v1.keras.initializers.glorot_uniform()
        k = 3

        weights['conv1'] = tf.get_variable('conv1', [k, k, self.channels, self.dim_hidden], initializer=conv_initializer, dtype=dtype)
        weights['b1'] = tf.Variable(tf.zeros([self.dim_hidden]))
        weights['conv2'] = tf.get_variable('conv2', [k, k, self.dim_hidden, self.dim_hidden], initializer=conv_initializer, dtype=dtype)
        weights['b2'] = tf.Variable(tf.zeros([self.dim_hidden]))
        weights['conv3'] = tf.get_variable('conv3', [k, k, self.dim_hidden, self.dim_hidden], initializer=conv_initializer, dtype=dtype)
        weights['b3'] = tf.Variable(tf.zeros([self.dim_hidden]))
        weights['conv4'] = tf.get_variable('conv4', [k, k, self.dim_hidden, self.dim_hidden], initializer=conv_initializer, dtype=dtype)
        weights['b4'] = tf.Variable(tf.zeros([self.dim_hidden]))

        if FLAGS.se:
            ratio = 8
            dim = self.dim_hidden
            for i in range(1, 5):
                weights['se_w1_'+str(i)] = tf.get_variable('se_w1_'+str(i), [1, 1, dim, dim // ratio], initializer=conv_initializer, dtype=dtype)
                weights['se_b1_'+str(i)] = tf.Variable(tf.zeros([dim // ratio]), name='se_b1_'+str(i))
                weights['se_w2_'+str(i)] = tf.get_variable('se_w2_'+str(i), [1, 1, dim // ratio, dim], initializer=conv_initializer, dtype=dtype)
                weights['se_b2_'+str(i)] = tf.Variable(tf.zeros([dim]), name='se_b2_'+str(i))

        if FLAGS.datasource == 'miniimagenet':
            final_size = self.img_size // 16
            weights['w5'] = tf.get_variable('w5', [self.dim_hidden*final_size*final_size, self.dim_output], initializer=fc_initializer)
            weights['b5'] = tf.Variable(tf.zeros([self.dim_output]), name='b5')
        else:
            weights['w5'] = tf.Variable(tf.random.normal([self.dim_hidden, self.dim_output]), name='w5')
            weights['b5'] = tf.Variable(tf.zeros([self.dim_output]), name='b5')
        return weights

    def forward_conv(self, inp, weights, reuse=False, scope='', training=False):
        channels = self.channels
        inp = tf.reshape(inp, [-1, self.img_size, self.img_size, channels])

        hidden1 = conv_block(inp, weights['conv1'], weights['b1'], reuse, scope+'0')
        if FLAGS.se:
            hidden1 = self.apply_se(hidden1, weights, 1)
        if FLAGS.mixstyle and training:
            hidden1 = apply_mixstyle(hidden1)
            
        hidden2 = conv_block(hidden1, weights['conv2'], weights['b2'], reuse, scope+'1')
        if FLAGS.se:
            hidden2 = self.apply_se(hidden2, weights, 2)
        if FLAGS.mixstyle and training:
            hidden2 = apply_mixstyle(hidden2)
            
        hidden3 = conv_block(hidden2, weights['conv3'], weights['b3'], reuse, scope+'2')
        if FLAGS.se:
            hidden3 = self.apply_se(hidden3, weights, 3)

        hidden4 = conv_block(hidden3, weights['conv4'], weights['b4'], reuse, scope+'3')
        if FLAGS.se:
            hidden4 = self.apply_se(hidden4, weights, 4)

        if FLAGS.datasource == 'miniimagenet':
            hidden4 = tf.reshape(hidden4, [-1, np.prod([int(dim) for dim in hidden4.get_shape()[1:]])])
        else:
            hidden4 = tf.reduce_mean(hidden4, [1, 2])

        return tf.matmul(hidden4, weights['w5']) + weights['b5']

    def construct_resnet_weights(self):
        weights = {}
        dtype = tf.float32
        conv_initializer = tf.compat.v1.keras.initializers.glorot_uniform()
        fc_initializer = tf.compat.v1.keras.initializers.glorot_uniform()
        k = 3
        dim = self.dim_hidden

        for i in range(1, 5):
            in_channels = self.channels if i == 1 else dim
            
            weights['res_c1_'+str(i)] = tf.get_variable('res_c1_'+str(i), [k, k, in_channels, dim], initializer=conv_initializer, dtype=dtype)
            weights['res_b1_'+str(i)] = tf.Variable(tf.zeros([dim]), name='res_b1_'+str(i))
            
            weights['res_c2_'+str(i)] = tf.get_variable('res_c2_'+str(i), [k, k, dim, dim], initializer=conv_initializer, dtype=dtype)
            weights['res_b2_'+str(i)] = tf.Variable(tf.zeros([dim]), name='res_b2_'+str(i))
            
            if in_channels != dim:
                weights['res_sc_'+str(i)] = tf.get_variable('res_sc_'+str(i), [1, 1, in_channels, dim], initializer=conv_initializer, dtype=dtype)
                weights['res_sc_b_'+str(i)] = tf.Variable(tf.zeros([dim]), name='res_sc_b_'+str(i))

            if FLAGS.se:
                ratio = 8
                weights['se_w1_'+str(i)] = tf.get_variable('se_w1_'+str(i), [1, 1, dim, dim // ratio], initializer=conv_initializer, dtype=dtype)
                weights['se_b1_'+str(i)] = tf.Variable(tf.zeros([dim // ratio]), name='se_b1_'+str(i))
                weights['se_w2_'+str(i)] = tf.get_variable('se_w2_'+str(i), [1, 1, dim // ratio, dim], initializer=conv_initializer, dtype=dtype)
                weights['se_b2_'+str(i)] = tf.Variable(tf.zeros([dim]), name='se_b2_'+str(i))

        if FLAGS.datasource == 'miniimagenet':
            final_size = self.img_size // 16
            weights['w5'] = tf.get_variable('w5', [dim*final_size*final_size, self.dim_output], initializer=fc_initializer)
            weights['b5'] = tf.Variable(tf.zeros([self.dim_output]), name='b5')
        else:
            weights['w5'] = tf.Variable(tf.random.normal([dim, self.dim_output]), name='w5')
            weights['b5'] = tf.Variable(tf.zeros([self.dim_output]), name='b5')
        return weights

    def forward_resnet(self, inp, weights, reuse=False, scope='', training=False):
        channels = self.channels
        inp = tf.reshape(inp, [-1, self.img_size, self.img_size, channels])
        hidden = inp
        
        for i in range(1, 5):
            shortcut = hidden
            
            hidden = tf.nn.conv2d(hidden, weights['res_c1_'+str(i)], [1,1,1,1], 'SAME') + weights['res_b1_'+str(i)]
            hidden = normalize(hidden, activation=tf.nn.relu, reuse=reuse, scope=scope+'res_b1_'+str(i))
            
            hidden = tf.nn.conv2d(hidden, weights['res_c2_'+str(i)], [1,1,1,1], 'SAME') + weights['res_b2_'+str(i)]
            hidden = normalize(hidden, activation=None, reuse=reuse, scope=scope+'res_b2_'+str(i))
            
            if 'res_sc_'+str(i) in weights:
                shortcut = tf.nn.conv2d(shortcut, weights['res_sc_'+str(i)], [1,1,1,1], 'SAME') + weights['res_sc_b_'+str(i)]
                shortcut = normalize(shortcut, activation=None, reuse=reuse, scope=scope+'res_sc_'+str(i))
            
            hidden = hidden + shortcut
            hidden = tf.nn.relu(hidden)
            
            if FLAGS.se:
                hidden = self.apply_se(hidden, weights, i)
            
            if FLAGS.max_pool:
                hidden = tf.nn.max_pool(hidden, [1,2,2,1], [1,2,2,1], 'VALID')
            else:
                hidden = tf.nn.max_pool(hidden, [1,2,2,1], [1,2,2,1], 'VALID')

            if FLAGS.mixstyle and training and i <= 2:
                hidden = apply_mixstyle(hidden)

        if FLAGS.datasource == 'miniimagenet':
            hidden = tf.reshape(hidden, [-1, np.prod([int(dim) for dim in hidden.get_shape()[1:]])])
        else:
            hidden = tf.reduce_mean(hidden, [1, 2])

        return tf.matmul(hidden, weights['w5']) + weights['b5']


