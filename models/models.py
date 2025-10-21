import torch.nn as nn
import torch.nn.functional as F
import torch
import dgl
import dgl.function as fn
import numpy as np
import torch.sparse
from models.layers import DGRecLayer
from models.layers import STAMLayer


class HeteroDotProductPredictor(nn.Module):
    def forward(self, graph, h, etype):
        with graph.local_scope():
            graph.ndata['h'] = h
            # 这行代码将输入的节点特征（node feature）存储在图的节点数据（node data）中，键为'h'
            graph.apply_edges(fn.u_dot_v('h', 'h', 'score'), etype=etype)
            # 这行代码对图的边（edges）应用一个函数fn.u_dot_v，该函数计算两个节点的特征
            # （在这种情况下，是键为'h'的特征）之间的点积，并将结果存储在边的数据（edgedata）中，
            # 键为'score'  函数的应用是根据边的类型（由etype指定）来选择的
            return graph.edges[etype].data['score']

'''共性表示S与私有表示P之间的独立性损失'''
class IndLoss(nn.Module):
    def __init__(self):
        super(IndLoss, self).__init__()
        
    def forward(self, phi_c_list, psi_p_list):
        # Correlation
        corr = 0
        for i in range(len(phi_c_list)):
            corr += compute_corr(phi_c_list[i], psi_p_list[i])
        return corr
    

def compute_corr(x1, x2):
    # Subtract the mean
    x1_mean = torch.mean(x1, 0, True)
    x1 = x1 - x1_mean
    x2_mean = torch.mean(x2, 0, True)
    x2 = x2 - x2_mean

    # Compute the cross correlation
    sigma1 = torch.sqrt(torch.mean(x1.pow(2)))
    sigma2 = torch.sqrt(torch.mean(x2.pow(2)))
    corr = torch.abs(torch.mean(x1*x2))/(sigma1*sigma2)

    return corr


class BaseGraphModel(nn.Module):
    def __init__(self, args, dataloader, data_config):
        super().__init__()
        self.args = args
        self.input_dim = args.embed_size  # input_dim
        self.input_length = args.maxlen
        self.layer_num = args.layers
        self.n_heads = args.n_heads
        self.hidden_dim = args.hidden_dim
        self.dim = args.dim  # FNN_dim
        self.n_fold = 10
        self.batch_size = args.batch_size
        self.graph = dataloader.train_graph
        self.train_csr = dataloader.train_csr
        self.category_dic = dataloader.category_dic
        self.user_number = dataloader.user_number
        self.item_number = dataloader.item_number
        self.num_layers = args.num_layers
        self.device = args.device
        self.n_users = data_config['n_users']
        self.n_items = data_config['n_items']
        self.norm_adj = data_config['norm_adj']
        self.mask = data_config['temporal_index']
        # print(self.mask.ndim)

        self.temporal_table = torch.nn.Parameter(torch.tensor(data_config['temporal_table']), requires_grad=False)
        # nn.init.normal_(self.temporal_table, mean=0, std=0.01)
        self.indices = np.squeeze(np.stack((np.repeat(np.arange(0, self.n_users + self.n_items),
                                                      self.input_length).reshape(-1, 1),
                                            data_config['temporal_table'].reshape(-1, 1)), 1))
        # print(self.indices.ndim)
        self.user_embedding = torch.nn.Parameter(torch.randn(self.graph.nodes('user').shape[0], self.input_dim))
        torch.nn.init.normal_(self.user_embedding, mean=0.0, std=0.01)
        # 为用户节点生成一个随机嵌入矩阵，并将其存储在实例变量self.user_embedding中。这个嵌入矩阵的形状是（用户节点的数量，嵌入维度）
        # shape[0]获取这个元组或列表的长度，也就是用户节点的数量
        self.item_embedding = torch.nn.Parameter(torch.randn(self.graph.nodes('item').shape[0], self.input_dim))
        torch.nn.init.normal_(self.item_embedding, mean=0.0, std=0.01)

        self.init_embeddings = torch.cat((self.user_embedding, self.item_embedding), dim=0)

        self.predictor = HeteroDotProductPredictor()
        self.Lndloss = IndLoss()

        self.build_model()

        self.node_features = {'user': self.user_embedding, 'item': self.item_embedding}

    def build_layer(self, idx):
        pass

    def build_model(self):
        self.layers = nn.ModuleList()
        for idx in range(self.layer_num):
            h2h = self.build_layer(idx)
            self.layers.append(h2h)

    def get_embedding(self):
        h = self.node_features
        # 字典h，在上方的BASEGRAPH中存在

        graph_user2item = dgl.edge_type_subgraph(self.graph, ['rate'])
        # 从原始图中提取出所有'rate'类型的边，得到一个子图graph_user2item。这个子图表示用户对物品的评分关系
        graph_item2user = dgl.edge_type_subgraph(self.graph, ['rated by'])
        # 从原始图中提取出所有'rated by'类型的边，得到一个子图graph_item2user。这个子图表示物品被哪些用户所评价

        for layer in self.layers:
            user_feat = h['user']
            item_feat = h['item']
            #############

            h_item = layer(graph_user2item, (user_feat, item_feat))
            h_user = layer(graph_item2user, (item_feat, user_feat))
            ######拼起来得到stam_weight,最后再分开
            h = {'user': h_user, 'item': h_item}
            # 更新操作
        return h

    def forward(self, graph_pos, graph_neg):
        h = self.get_embedding()
        score_pos = self.predictor(graph_pos, h, 'rate')
        score_neg = self.predictor(graph_neg, h, 'rate')
        return score_pos, score_neg
        # 这是一个定义在某个类中的前向传播函数。这个函数接收两个图（graph_pos和graph_neg）作为输入，
        # 然后使用图的位置信息和一些其他参数来预测或计算出对应的分数（score_pos和score_neg）。
        # 这个函数主要在做图的相似度或者距离计算

    def get_score(self, h, users):
        user_embed = h['user'][users]
        item_embed = h['item']
        scores = torch.mm(user_embed, item_embed.t())
        return scores


class DGRec(BaseGraphModel):
    def __init__(self, args, dataloader, data_config):
        super(DGRec, self).__init__(args, dataloader, data_config)
        self.W = torch.nn.Parameter(torch.randn(self.args.embed_size, self.args.embed_size)).to(self.device)
        nn.init.normal_(self.W, mean=0, std=0.01)
        self.a = torch.nn.Parameter(torch.randn(self.args.embed_size)).to(self.device)
        nn.init.normal_(self.a, mean=0, std=0.01)
        # 这里调用了注意力层
        self.stam_layer = STAMLayer(input_dim=self.input_dim, n_heads=self.n_heads,
                                    input_length=self.input_length, hidden_dim=self.hidden_dim)
        # # 对比学习参数
        # self.ssl_temp = args.ssl_temp
        # self.ssl_reg_inter = eval(args.ssl_reg_inter)
        # self.ssl_mode_inter = args.ssl_inter_mode
        # self.topk1_user = args.topk1_user
        # self.topk1_item = args.topk1_item
        # self.user_indices_remove, self.item_indices_remove = None, None

        self.A_new_long, self.A_new_short = self.get_stam_weights()
        self.A_new_long = self.A_new_long.to(self.device)
        self.A_new_short = self.A_new_short.to(self.device)
        # self.All_final_embedding = self.get_stam_weight()
        self.All_final_embedding_long, self.All_final_embedding_short = self.get_stam_weight()

        adj_matrix_long, adj_matrix_short = self.generate_adjacency_matrices(self.All_final_embedding_long, self.All_final_embedding_short)
        print("adj_matrix_long张量所在设备：", adj_matrix_long.device)
        self.graph_long = self.convert_adj_matrix_to_graph(adj_matrix_long, edge_type='long')
        self.graph_short = self.convert_adj_matrix_to_graph(adj_matrix_short, edge_type='short')

    def forward(self, graph_pos, graph_neg): 
        h, ssl_loss = self.get_embedding()
        score_pos = self.predictor(graph_pos, h, 'rate')
        score_neg = self.predictor(graph_neg, h, 'rate')
        # ssl_loss = self.Contrastive(self.All_final_embedding_long_1, self.All_final_embedding_short_1)
        # embedding_long = F.normalize(self.All_final_embedding_long_1, p=2, dim=1).to(self.device)
        # embedding_short = F.normalize(self.All_final_embedding_short_1, p=2, dim=1).to(self.device)
        # ssl_loss = torch.mean((self.All_final_embedding_long - self.All_final_embedding_short) ** 2).to(self.device)
        return score_pos, score_neg, ssl_loss
        # 这是一个定义在某个类中的前向传播函数。这个函数接收两个图（graph_pos和graph_neg）作为输入，
        # 然后使用图的位置信息和一些其他参数来预测或计算出对应的分数（score_pos和score_neg）。
        # 这个函数主要在做图的相似度或者距离计算

    def convert_adj_matrix_to_graph(self, adj_matrix, edge_type):
        """
        将一个邻接矩阵转换为 DGL 异构图的形式
        :param adj_matrix: 邻接矩阵，形状为 (num_users, num_items)，可以是 torch.Tensor 或 numpy.array，
                        非零位置表示用户与物品之间存在交互
        :param num_users: 用户总数
        :param num_items: 物品总数
        :param edge_type: 字符串，作为边类型的名称（例如 'rate_long' 或 'rate_short'）
        :return: DGL 异构图，包含正向边和反向边
        """
        # 如果不是 torch.Tensor，则转换为 tensor
        if not isinstance(adj_matrix, torch.Tensor):
            adj_matrix = torch.tensor(adj_matrix, dtype=torch.float32)
        
        # 找到非零元素的位置：返回形状为 (num_edges, 2) 的张量，每行 [user, item]
        nonzero_idx = (adj_matrix != 0).nonzero(as_tuple=False)
        user_idx = nonzero_idx[:, 0]
        item_idx = nonzero_idx[:, 1]
        
        # 构造边字典，构造正向边和反向边
        graph_data = {
            ('user', f"rate_{edge_type}", 'item'): (user_idx, item_idx),
            ('item', f"rated by_{edge_type}", 'user'): (item_idx, user_idx)
        }
        
        # 创建异构图，指定节点数（与 read_train_graph 中一致）
        graph = dgl.heterograph(graph_data).to(self.device)
        category_tensor = torch.tensor(list(self.category_dic.values()), dtype=torch.long).unsqueeze(1).to(self.device)
        user_category = torch.zeros(self.user_number, 1, device=self.device) - 1
        graph.ndata['category'] = {'item': category_tensor, 'user': user_category}
        graph
        return graph

    def get_embedding(self):
        # 假设self.init_embeddings是一个张量
        # 首先，我们需要知道每个张量的长度
        # user_embedding_length = len(self.user_embedding)
        # item_embedding_length = len(self.item_embedding)
        # print(self.A_new.shape)
        # self.A_new = torch.nn.Parameter(self.A_new)
        # 然后，我们可以使用torch.split将init_embeddings拆分为user_embeddings和item_embeddings
        # user_embeddings, item_embeddings = torch.split(self.All_final_embedding, [user_embedding_length,
        #                                                                           item_embedding_length],
        #                                                dim=0)
        user_embeddings_long, item_embeddings_long, user_embeddings_short, item_embeddings_short = self.decompose_interest(self.All_final_embedding_long, self.All_final_embedding_short)
        # user_embeddings = user_embeddings.to('cuda:0')
        # item_embeddings = item_embeddings.to('cuda:0')

        self.user_embedding_long = torch.nn.Parameter(user_embeddings_long).to(self.device)
        self.user_embedding_short = torch.nn.Parameter(user_embeddings_short).to(self.device)
        self.item_embedding_long = torch.nn.Parameter(item_embeddings_long).to(self.device)
        self.item_embedding_short = torch.nn.Parameter(item_embeddings_short).to(self.device)

        # print(self.user_embedding.device)
        # print(self.user_embedding)
        # self.user_embedding = torch.nn.functional.embedding(self.user_embedding, self.All_final_embedding)
        # self.item_embedding = torch.nn.functional.embedding(self.item_embedding, self.All_final_embedding)
        user_embed_long = [self.user_embedding_long]
        user_embed_short = [self.user_embedding_short]
        item_embed_long = [self.item_embedding_long]
        item_embed_short = [self.item_embedding_short]
        # print("user_embed_long张量所在设备：", user_embed_long.device)
        
        h_long = self.node_features
        h_short = self.node_features
        # print("h_short张量所在设备：", h_short.device)
        

        for layer in self.layers:
            h_item_long = layer(self.graph, h_long, ('user', 'rate', 'item'))
            # 每一层都可以调用这个STAM，得到对应的STAM_weight值
            h_user_long = layer(self.graph, h_long, ('item', 'rated by', 'user'))
            h_long = {'user': h_user_long, 'item': h_item_long}

            user_embed_long.append(h_user_long)
            item_embed_long.append(h_item_long)


        for layer in self.layers:
            h_item_short = layer(self.graph, h_short, ('user', 'rate', 'item'))
            # 每一层都可以调用这个STAM，得到对应的STAM_weight值
            h_user_short = layer(self.graph, h_short, ('item', 'rated by', 'user'))
            h_short = {'user': h_user_short, 'item': h_item_short}

            user_embed_short.append(h_user_short)
            item_embed_short.append(h_item_short)


        loss = self.Lndloss(user_embed_long, user_embed_short)
        loss = 0.001 * loss

        user_embed_long = self.layer_attention(user_embed_long, self.W, self.a)
        user_embed_short = self.layer_attention(user_embed_short, self.W, self.a)
        item_embed_long = self.layer_attention(item_embed_long, self.W, self.a)
        item_embed_short = self.layer_attention(item_embed_short, self.W, self.a)

        ha = 0.95
        user_embed = ha * user_embed_long + (1 - ha) * user_embed_short
        item_embed = item_embed_long
        h = {'user': user_embed, 'item': item_embed}
        # h_long = {'user': user_embed_long, 'item': item_embed_long}
        # h_short = {'user': user_embed_short, 'item': item_embed_short}
        # h = {}
        # for key in h_long:
        #     ha = 1
        #     h[key] = ha * h_long[key] + (1 - ha) * h_short[key]
        return h, loss




    def decompose_interest(self, All_final_embedding_long, All_final_embedding_short):
        user_embedding_length = len(self.user_embedding)
        item_embedding_length = len(self.item_embedding)

        # 获取用户和物品的长短期嵌入
        user_embeddings_long, item_embeddings_long = torch.split(All_final_embedding_long, [user_embedding_length,
                                                                                item_embedding_length],
                                                    dim=0)
        user_embeddings_short, item_embeddings_short = torch.split(All_final_embedding_short, [user_embedding_length,
                                                                                item_embedding_length],
                                                    dim=0)
        return user_embeddings_long, item_embeddings_long, user_embeddings_short, item_embeddings_short
    
    def calculate_match_scores(self, user_embeddings, item_embeddings):
            """
            计算长期和短期匹配得分
            :param user_embeddings: 用户嵌入，形状为 (batch_size, user_embedding_dim)
            :param item_embeddings: 物品嵌入，形状为 (batch_size, item_embedding_dim)
            :return: 返回长期和短期匹配得分
            """
            user_embeddings_long, item_embeddings_long, user_embeddings_short, item_embeddings_short = self.decompose_interest(user_embeddings, item_embeddings)

            # 计算长期匹配得分
            # print("------------")
            # print(user_embeddings_long.shape)
            # print(item_embeddings_long.shape)
            score_long = torch.matmul(user_embeddings_long, item_embeddings_long.T)  # (batch_size,)
            
            # 计算短期匹配得分
            score_short = torch.matmul(user_embeddings_short, item_embeddings_short.T)  # (batch_size,)
            
            return score_long, score_short
    
    def generate_adjacency_matrices(self, user_embeddings, item_embeddings, threshold=0.0):
        """
        生成长期和短期兴趣的邻接矩阵
        :param user_embeddings: 用户嵌入，形状为 (batch_size, user_embedding_dim)
        :param item_embeddings: 物品嵌入，形状为 (batch_size, item_embedding_dim)
        :param threshold: 匹配得分阈值，低于此阈值的物品将不与用户建立连接
        :return: 返回长期和短期邻接矩阵
        """ 
        # 获取原始的邻接矩阵（交互记录）
        # adj_matrix = self.train_csr.todense()  # (num_users, num_items)
        adj_matrix = torch.tensor(self.train_csr.todense(), dtype=torch.float32, device=self.device)
        # 计算用户与物品的长期和短期兴趣得分
        score_long, score_short = self.calculate_match_scores(user_embeddings, item_embeddings)
        
        # 基于原始邻接矩阵与得分计算最终的长期和短期邻接矩阵
        score_long = (score_long > score_short).float()
        score_short = (score_short >= score_long).float()
        adj_matrix_long = score_long * adj_matrix  # 使用PyTorch的逐元素乘法
        adj_matrix_short = score_short * adj_matrix

        return adj_matrix_long, adj_matrix_short



    def build_layer(self, idx):
        return DGRecLayer(self.args)

    def layer_attention(self, ls, W, a):
        tensor_layers = torch.stack(ls, dim=0)
        weight = torch.matmul(tensor_layers, W)
        weight = F.softmax(torch.matmul(weight, a), dim=0).unsqueeze(-1)
        tensor_layers = torch.sum(tensor_layers * weight, dim=0)
        return tensor_layers
        # 计算沿着堆叠维度的均值
        # tensor_layers = torch.mean(tensor_layers, dim=0)
        # return tensor_layers



    def get_temporal_neighbors(self, input_idx):
        neigh_idx = F.embedding(input_idx, self.temporal_table)
        # [len(input_idx), S]
        stam_inputs = F.embedding(neigh_idx, self.init_embeddings)
        # [len(input_idx), S, d]
        return stam_inputs

    def get_stam_weights(self):
        # obtain spatiotemporal attention weights [M+N, M+N]
        length = self.n_users + self.n_items

        stam_batch_size = self.batch_size // 8
        # 整除（也称为地板除）操作符
        batch_num = int(length // stam_batch_size)

        # print(batch_num)  # 109
        for i in range(batch_num):
            start = i * stam_batch_size
            end = (i + 1) * stam_batch_size
            input_idx_batch = torch.arange(start, end)
            stam_inputs = self.get_temporal_neighbors(input_idx_batch)
            """stamlayer的call在这里调用""" 
            stam_outs_long, stam_outs_short = self.stam_layer(stam_inputs)  # spatiotemporal neighbor embeddings [batch_size, S, d]
            # print(stam_outs_batch.shape)
            W_1 = torch.nn.functional.embedding(input_idx_batch, self.init_embeddings).unsqueeze(
                1)  # [batch_size, 1, d]
            # 分别计算长期分支的权重
            weights_long_batch = F.softmax(torch.squeeze(torch.matmul(stam_outs_long, W_1.transpose(1, 2))),
                                           dim=1)  # [batch_size, S]
            # 分别计算短期分支的权重
            weights_short_batch = F.softmax(torch.squeeze(torch.matmul(stam_outs_short, W_1.transpose(1, 2))),
                                            dim=1) # [batch_size, S]
            if i == 0:
                stam_weights_long = weights_long_batch
                stam_weights_short = weights_short_batch
            else:
                stam_weights_long = torch.cat((stam_weights_long, weights_long_batch), dim=0)
                stam_weights_short = torch.cat((stam_weights_short, weights_short_batch), dim=0)
            # print(stam_weights.shape)
        input_idx_last = torch.arange(batch_num * stam_batch_size, self.n_users + self.n_items)
        stam_inputs = self.get_temporal_neighbors(input_idx_last)  # [batch_size, S, d]
        # stam_outs_batch = self.stam_layer(stam_inputs)
        stam_outs_long, stam_outs_short = self.stam_layer(stam_inputs)
        W_1 = torch.nn.functional.embedding(input_idx_last, self.init_embeddings).unsqueeze(1)  # [batch_size, 1, d]
        # stam_weights_batch = F.softmax(torch.squeeze(torch.matmul(stam_outs_batch, torch.transpose(W_1, 1, 2))),
        #                                dim=1)  # [batch_size, S]
        weights_long_batch = F.softmax(torch.squeeze(torch.matmul(stam_outs_long, W_1.transpose(1, 2))),
                                        dim=1)  # [batch_size, S]
        # 分别计算短期分支的权重
        weights_short_batch = F.softmax(torch.squeeze(torch.matmul(stam_outs_short, W_1.transpose(1, 2))),
                                        dim=1) # [batch_size, S]
        # stam_weights = torch.cat((stam_weights, stam_weights_batch), dim=0)
        stam_weights_long = torch.cat((stam_weights_long, weights_long_batch), dim=0)
        stam_weights_short = torch.cat((stam_weights_short, weights_short_batch), dim=0)

        # adj_mask = torch.multiply(stam_weights, torch.Tensor(self.mask))
        adj_mask_long = torch.multiply(stam_weights_long, torch.Tensor(self.mask))
        adj_mask_short = torch.multiply(stam_weights_short, torch.Tensor(self.mask))


        # print(adj_mask)
        # adj_sum = torch.where(torch.sum(adj_mask, dim=1, keepdim=True).isnan(), torch.zeros_like(adj_mask),
        #                       adj_mask / torch.sum(adj_mask, dim=1, keepdim=True))
        adj_sum_long = torch.where(torch.sum(adj_mask_long, dim=1, keepdim=True).isnan(), torch.zeros_like(adj_mask_long),
                              adj_mask_long / torch.sum(adj_mask_long, dim=1, keepdim=True))
        adj_sum_short = torch.where(torch.sum(adj_mask_short, dim=1, keepdim=True).isnan(), torch.zeros_like(adj_mask_short),
                              adj_mask_short / torch.sum(adj_mask_short, dim=1, keepdim=True))
        
        bool_mask = self.mask > 0
        bool_mask = torch.from_numpy(bool_mask)
        # adj = torch.masked_select(adj_sum, bool_mask)
        
        adj_long = torch.masked_select(adj_sum_long, bool_mask)
        adj_short = torch.masked_select(adj_sum_short, bool_mask)
        # print(bool_mask.reshape(1, -1)[0].view(-1, 1).repeat(1,2).shape)

        adj_indices = torch.masked_select(torch.from_numpy(self.indices),
                                          bool_mask.reshape(1, -1)[0].view(-1, 1).repeat(1, 2))
        adj_indices = adj_indices.tolist()
        adj_indices = [adj_indices[i:i + 2] for i in range(0, len(adj_indices), 2)]
        adj_indices = torch.tensor(adj_indices)
        # print(adj_indices)
        # print(adj.shape)
        # self.stam_weights = torch.sparse.FloatTensor(adj_indices.t(), adj, torch.Size(
        #     [self.n_users + self.n_items, self.n_users + self.n_items]))
        self.stam_weights_long = torch.sparse.FloatTensor(adj_indices.t(), adj_long, torch.Size(
            [self.n_users + self.n_items, self.n_users + self.n_items]))
        self.stam_weights_short = torch.sparse.FloatTensor(adj_indices.t(), adj_short, torch.Size(
            [self.n_users + self.n_items, self.n_users + self.n_items]))
        # print(self.init_embeddings.shape)
        # print(self.stam_weights.shape)
        return self.stam_weights_long, self.stam_weights_short

    def get_stam_weight(self):
        # stacking L layers
        ego_embeddings = self.init_embeddings.to(self.device)
        # all_embeddings = [ego_embeddings]
        all_embeddings_long = [ego_embeddings]
        all_embeddings_short = [ego_embeddings]
        for k in range(self.num_layers):
            # side_embeddings = torch.sparse.mm(self.A_new, ego_embeddings)
            side_embeddings_long = torch.sparse.mm(self.A_new_long, ego_embeddings).to(self.device)
            side_embeddings_short = torch.sparse.mm(self.A_new_short, ego_embeddings).to(self.device)
            

            # all_embeddings += [ego_embeddings]
            all_embeddings_long += [side_embeddings_long]
            all_embeddings_short += [side_embeddings_short]

        # all_embeddings = torch.stack(all_embeddings, dim=1)
        # all_embeddings = torch.mean(all_embeddings, dim=1, keepdim=False)
        all_embeddings_long = torch.stack(all_embeddings_long, dim=1).to(self.device)
        all_embeddings_long = torch.mean(all_embeddings_long, dim=1, keepdim=False).to(self.device)
        all_embeddings_short = torch.stack(all_embeddings_short, dim=1).to(self.device)
        all_embeddings_short = torch.mean(all_embeddings_short, dim=1, keepdim=False).to(self.device)

        # print(all_embeddings.shape)
        # print(all_embeddings)
        return all_embeddings_long, all_embeddings_short
