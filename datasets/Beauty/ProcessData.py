from collections import defaultdict
import os
import math
import random
import datetime
import pandas as pd

file_name = "UserBehavior.txt"
write_file = "user_item.txt"

def data_split(path, filename, total_num, split_num):
    user_bh = defaultdict(list)
    user_bh_test = defaultdict(list)
    user_bh_train = defaultdict(list)
    fr = open(filename, 'r')
    for line in fr:
        user, item = line.strip('\n').split(',')
        user_bh[user].append(item)

    random.seed(10)
    num = random.random()
    for key in user_bh:
        length = len(user_bh[key])
        test_length = length * 1.0 / total_num * split_num
        if math.modf(test_length)[0] > num:
            test_length = int(math.modf(test_length)[1]) + 1
        else:
            test_length = int(math.modf(test_length)[1])
        train_length = length - test_length
        user_bh_train[key].extend(user_bh[key][0: train_length])
        user_bh_test[key].extend(user_bh[key][train_length:])

    if not os.path.exists(path):
        os.makedirs(path)
    f_train = open(os.path.join(path, 'train.txt'), 'w')
    f_test = open(os.path.join(path, 'test.txt'), 'w')
    for key in user_bh_train:
        for item in user_bh_train[key]:
            f_train.write(str(key) + ',' + str(item) + '\n')
    for key in user_bh_test:
        for item in user_bh_test[key]:
            f_test.write(str(key) + ',' + str(item) + '\n')


data_split('../Beauty/TempData_train_test/', write_file, 10, 2)
data_split('../Beauty/Train_Validation/', '../Beauty/TempData_train_test/train.txt', 8, 2)
