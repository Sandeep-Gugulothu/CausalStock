import numpy as np
import matplotlib.pyplot as plt
import pdb

# 创建一个示例的热力图数据，这里用一个 5x5 的随机矩阵作为示例
# A_samples_noconnect = np.load('/data/shuqili/causica-0.0.0/A_samples.npy')
# W_adjs_noconnect = np.load('/data/shuqili/causica-0.0.0/W_adjs.npy')

A_samples_connect = np.load('/data/shuqili/causica-0.0.0/A_samples.npy')
W_adjs_connect = np.load('/data/shuqili/causica-0.0.0/W_adjs.npy')

label = ['XOM', 'RDS-B', 'PTR', 'CVX', 'TOT', 'BP', 'BHP', 'SNP', 'SLB', 'BBL', 'AAPL', 'PG', 'BUD', 'KO', 'PM',
         'TM', 'PEP', 'UN', 'UL', 'MO', 'JNJ', 'PFE', 'NVS', 'UNH', 'MRK', 'AMGN', 'MDT', 'ABBV', 'SNY', 'CELG',
         'AMZN', 'WMT', 'CMCSA', 'HD', 'DIS', 'MCD', 'CHTR', 'UPS', 'PCLN','NEE', 'DUK', 'D', 'SO', 'NGG', 'AEP', 
         'PCG', 'EXC', 'SRE', 'PPL', 'IEP', 'HRG', 'CODI', 'REX', 'SPLP', 'PICO', 'BCH', 'BSAC', 'BRK-A', 'JPM',
         'WFC', 'BAC', 'V', 'C', 'HSBC', 'MA', 'GE', 'MMM', 'BA', 'HON', 'UTX', 'LMT', 'CAT', 'GD', 'DHR', 'ABB',
         'GOOG', 'MSFT', 'FB', 'T', 'CHL', 'ORCL', 'TSM', 'VZ', 'INTC', 'CSCO']
label1 = ['GOOG', 'MSFT', 'FB', 'T', 'CHL', 'ORCL', 'TSM', 'VZ', 'INTC', 'CSCO']
assert len(label) == 85
# 使用 imshow() 函数绘制热力图
# pdb.set_trace()
plt.imshow(W_adjs_connect[0,0,-10:,-10:], cmap='hot', interpolation='nearest')
plt.colorbar()  # 添加颜色条
plt.title('Heatmap Example')
plt.xlabel('X Axis')
# plt.xticks(label)
plt.ylabel('Y Axis')
# plt.yticks(label)

plt.savefig('/data/shuqili/causica-0.0.0/W_adjs_connect.png', dpi=500)
