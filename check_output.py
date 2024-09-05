import pandas as pd

def validate(table):
    if set(table.campaign)!=set(range(1,11)) or len(table)!=10 or not table.deliveries.gt(0).all():
        raise ValueError('Expected ten campaigns')
    for c in ['view_rate','completion','view_then_done','purchase_after']:
        if not table[c].between(0,1).all():
            raise ValueError(c)
    if (table.view_then_done>table[['completion','view_rate']].min(axis=1)).any():
        raise ValueError('Invalid funnel')

if __name__=='__main__':
    table = pd.read_csv('output/funnel.csv')
    validate(table)
    print(table.deliveries.sum(),'deliveries')
