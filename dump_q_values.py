import argparse
import numpy as np
import os

ACTION_NAMES = {0: 'LEFT', 1: 'DOWN', 2: 'RIGHT', 3: 'UP'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--in', dest='infile', default='saved_q_move_goal_300.npy', help='Input .npy Q-table')
    parser.add_argument('--out-csv', dest='outcsv', default='saved_q_move_goal_300.csv', help='Output CSV file')
    parser.add_argument('--print-matrix', action='store_true', help='Print per-cell Q-values matrix')
    args = parser.parse_args()

    infile = args.infile
    if not os.path.isabs(infile):
        infile = os.path.join(os.getcwd(), infile)

    if not os.path.exists(infile):
        print(f"Q-file not found: {infile}")
        return

    Q = np.load(infile)
    print(f"Loaded Q from {infile} with shape {Q.shape}")

    # Save CSV with columns: row,col,action,action_name,qvalue
    rows = []
    nrow, ncol, na = Q.shape
    for i in range(nrow):
        for j in range(ncol):
            for a in range(na):
                rows.append((i, j, a, ACTION_NAMES.get(a, str(a)), float(Q[i, j, a])))

    import csv
    outcsv = args.outcsv
    if not os.path.isabs(outcsv):
        outcsv = os.path.join(os.getcwd(), outcsv)
    d = os.path.dirname(outcsv)
    if d:
        os.makedirs(d, exist_ok=True)

    with open(outcsv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['row', 'col', 'action', 'action_name', 'qvalue'])
        for r in rows:
            writer.writerow(r)

    print(f"Wrote CSV to {outcsv}")

    # Print a readable matrix: for each cell show [L,D,R,U]
    if args.print_matrix:
        print('\nPer-cell Q-values:')
        for i in range(nrow):
            for j in range(ncol):
                vals = Q[i, j]
                vals_str = '[' + ', '.join(f"{v:.3f}" for v in vals) + ']'
                print(f"({i},{j}): {vals_str}")

    # Also print the greedy policy derived from Q
    policy = np.argmax(Q, axis=2)
    print('\nDerived greedy policy (action indices):')
    for i in range(nrow):
        print(' '.join(str(int(x)) for x in policy[i]))


if __name__ == '__main__':
    main()
