"""
command line arguments for PALA

"""

import argparse
def getargs():

    parser=argparse.ArgumentParser(description='PALA')

    parser.add_argument("--source",type=str,default='ACMv9',help="source domain")
    parser.add_argument("--target",type=str,default='Citationv1',help="target domain")
    parser.add_argument("--learning_rate", type=float, default=0.01)
    parser.add_argument("--imbalance_factor", type=int, default=20,help="imbalance ratio of source")
    parser.add_argument("--weight_decay", type=float, default=1e-3,help="weight decay rate for GNN")
    parser.add_argument("--drop_out", type=float, default=1e-1,help="drop out rate for GNN")
    parser.add_argument("--encoder_dim", type=int, default=512,help="dimension of encoder")
    parser.add_argument("--device", type=str, default='cuda')
    parser.add_argument("--epochs", type=int, default=200,help="training epoch")
    parser.add_argument("--beta", type=float, default=0.9,help="the hyper to update elr_loss memory_bank")
    parser.add_argument("--epsilon", type=float, default=0.2,help="the hyper parameter of linear interpolation")
    parser.add_argument("--gamma", type=int, default=5,help="the number of positive/negative samples")
    parser.add_argument("--anchor_num", type=int, default=200,help="anchor nodes numbers")
    parser.add_argument("--times", type=int, default=5, help="number of training times")

    args=parser.parse_args()

    return args
