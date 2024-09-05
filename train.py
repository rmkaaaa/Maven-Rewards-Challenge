from pathlib import Path
import json
import numpy as np
import pandas as pd
out = Path('output')
out.mkdir(exist_ok=True)
scores = {}
def log(name, value):
    scores[name] = float(value)
    print(name,round(value,7))
import ast
import sqlite3
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
# %% Load customers | Загрузка customers
customers = pd.read_csv('data/customers.csv')
print(customers.shape)
# %% Load offers | Загрузка offers
offers = pd.read_csv('data/offers.csv')
print(offers.shape)
# %% Load events | Загрузка events
events = pd.read_csv('data/events.csv')
print(events.shape)
# %% Load data_dictionary | Загрузка data_dictionary
data_dictionary = pd.read_csv('data/data_dictionary.csv')
print(data_dictionary.shape)
# %% Verify foreign keys | Внешние ключи
assert customers.customer_id.is_unique and offers.offer_id.is_unique
assert events.customer_id.isin(customers.customer_id).all()
print(events.event.value_counts())
# %% Inspect customer coverage | Полнота анкет
print(customers.isna().mean())
# %% Handle age sentinel | Условное значение возраста
customers.loc[customers.age==118,'age'] = np.nan
print(customers.age.describe())
# %% Decode membership dates | Даты регистрации
customers['joined'] = pd.to_datetime(customers.became_member_on.astype(str),format='%Y%m%d')
print(customers.joined.dt.year.value_counts())
# %% Flag marketing channels | Каналы коммуникации
for c in ['web','email','mobile','social']:
    offers[c] = offers.channels.map(lambda s:c in ast.literal_eval(s))
print(offers.groupby('offer_type').size())
# %% Parse event payloads | Поля событий
values = events.value.map(ast.literal_eval)
events['offer_id'] = values.map(lambda d:d.get('offer id',d.get('offer_id')))
events['amount'] = values.map(lambda d:d.get('amount'))
assert events.offer_id.dropna().isin(offers.offer_id).all()
# %% Validate time range | Временной диапазон
assert events.time.between(0,719).all()
print(events.time.agg(['min','max']))
# %% Separate purchases | Отбор покупок
sales = events[events.event.eq('transaction')].copy()
assert sales.amount.notna().all()
print(sales.amount.describe())
# %% Create an in-memory database | База в памяти
db = sqlite3.connect(':memory:')
for name,df in [('customers',customers),('offers',offers),('sales',sales),('events',events)]:
    df.to_sql(name,db,index=False)
def query(sql):
    return pd.read_sql_query(sql,db)
# %% Daily receipts | Дневная выручка
print(query('SELECT time/24 day, COUNT(*) purchases, ROUND(SUM(amount),2) revenue FROM sales GROUP BY day').round(3))
# %% Weekly active buyers | Активные покупатели по неделям
print(query('SELECT time/168 week,COUNT(DISTINCT customer_id) buyers FROM sales GROUP BY week').round(3))
# %% Campaign waves | Волны рассылки
print(query("SELECT time,COUNT(*) sent FROM events WHERE event='offer received' GROUP BY time").round(3))
# %% Membership cohorts | Годы регистрации
print(query('SELECT became_member_on/10000 cohort, COUNT(DISTINCT customer_id) buyers,AVG(amount) ticket FROM customers JOIN sales USING(customer_id) GROUP BY cohort').round(3))
# %% Basket distribution | Размер чека
print(query('SELECT CAST(amount/10 AS INTEGER) band, COUNT(*) n FROM sales GROUP BY band ORDER BY n DESC LIMIT 10').round(3))
# %% Customer purchase counts | Частота покупок
print(query('SELECT n,COUNT(*) users FROM (SELECT customer_id,COUNT(*) n FROM sales GROUP BY customer_id) GROUP BY n ORDER BY n LIMIT 12').round(3))
# %% Reconcile revenue | Сверка выручки
assert np.isclose(query('SELECT SUM(amount) total FROM sales').total.iloc[0],sales.amount.sum())
log('sales_usd',sales.amount.sum())
# %% Build RFM metrics | Давность, частота и сумма
rfm = sales.groupby('customer_id').agg(last=('time','max'),frequency=('time','size'),money=('amount','sum'))
rfm['recency'] = 720-rfm.pop('last')
print(rfm.describe())
# %% Scale skewed indicators | Масштабирование показателей
matrix = StandardScaler().fit_transform(np.log1p(rfm))
print(matrix.shape)
# %% Fit 2 customer clusters | Сегментация на 2 групп
km = KMeans(n_clusters=2,random_state=11,n_init=10).fit(matrix)
log('inertia_2',km.inertia_)
# %% Fit 3 customer clusters | Сегментация на 3 групп
km = KMeans(n_clusters=3,random_state=11,n_init=10).fit(matrix)
log('inertia_3',km.inertia_)
# %% Fit 4 customer clusters | Сегментация на 4 групп
km = KMeans(n_clusters=4,random_state=11,n_init=10).fit(matrix)
log('inertia_4',km.inertia_)
rfm['segment'] = km.labels_
# %% Fit 5 customer clusters | Сегментация на 5 групп
km = KMeans(n_clusters=5,random_state=11,n_init=10).fit(matrix)
log('inertia_5',km.inertia_)
# %% Fit 6 customer clusters | Сегментация на 6 групп
km = KMeans(n_clusters=6,random_state=11,n_init=10).fit(matrix)
log('inertia_6',km.inertia_)
# %% Describe four buyer groups | Описание четырёх сегментов
print(rfm.groupby('segment').agg({'frequency':['size','mean'],'money':'mean','recency':'mean'}).round(2))
# %% Anchor each exposure | Ключи рассылок
keys = ['customer_id','offer_id']
sent = events.loc[events.event=='offer received',keys+['time']].rename(columns={'time':'start'})
sent = sent.sort_values('start').reset_index(drop=True)
assert not sent.duplicated(keys+['start']).any()
print(len(sent))
# %% Bound attribution windows | Окна атрибуции
sent['next'] = sent.groupby(keys).start.shift(-1).fillna(720)
sent = sent.merge(offers,on='offer_id',validate='many_to_one')
sent['end'] = sent.start+24*sent.duration
sent['observed'] = sent.end<=720
print(sent.observed.value_counts())
# %% Match views and completions | Привязка просмотров и выполнений
sent['delivery'] = sent.index
def attach(event):
    actions = events.loc[events.event==event,keys+['time']].merge(sent,on=keys)
    valid = actions[(actions.time>=actions.start)&(actions.time<actions['end'])&(actions.time<actions['next'])]
    return valid.groupby('delivery').time.min()
sent['view'] = attach('offer viewed')
sent['done'] = attach('offer completed')
print(sent[['view','done']].count())
# %% Identify events in the same hour | События с одинаковым временем
sent['viewed'] = sent.view.notna()
sent['completed'] = sent.done.notna()
sent['ordered'] = sent.view < sent.done
print('Simultaneous',sent.view.eq(sent.done).sum())
# %% Find purchases before views | Покупки до просмотра
pairs = sent[['customer_id','delivery','start','view','end','next']].merge(sales[['customer_id','time']],on='customer_id')
pairs = pairs[(pairs.time>=pairs.start)&(pairs.time<pairs.end)&(pairs.time<pairs['next'])]
sent['before'] = sent.index.isin(pairs.loc[pairs.time<pairs.view,'delivery'])
print(sent.before.sum())
# %% Flag purchases after views | Покупки после просмотра
sent['after'] = sent.index.isin(pairs.loc[pairs.time>pairs.view,'delivery'])
print(sent.after.sum())
# %% Restrict to complete windows | Отбор полных окон
full = sent[sent.observed & (sent.end<=sent['next'])].copy()
full['campaign'] = full.offer_id.map(dict(zip(offers.offer_id,range(1,11))))
print(full.shape)
# %% Summarize funnel stages | Этапы воронки
def funnel(by):
    return full.groupby(by).agg(deliveries=('delivery','size'),view_rate=('viewed','mean'),
        completion=('completed','mean'),view_then_done=('ordered','mean'),purchase_after=('after','mean'))
print(funnel('offer_type').round(4))
# %% Compare by difficulty | Сравнение по порогу
print(funnel('difficulty').round(4))
# %% Compare by reward | Сравнение по награде
print(funnel('reward').round(4))
# %% Compare by duration | Сравнение по сроку
print(funnel('duration').round(4))
# %% Compare by web | Сравнение по вебу
print(funnel('web').round(4))
# %% Compare by mobile | Сравнение по мобильному каналу
print(funnel('mobile').round(4))
# %% Compare by social | Сравнение по социальным сетям
print(funnel('social').round(4))
# %% Compare by start | Сравнение по времени старта
print(funnel('start').round(4))
# %% Inspect offer 1 timing | Время реакции на предложение 1
subset = full[full.campaign==1]
log('view_rate_1',subset.viewed.mean())
print('Median hours to view',(subset.view-subset.start).median(),'purchases before view',subset.before.sum())
# %% Inspect offer 2 timing | Время реакции на предложение 2
subset = full[full.campaign==2]
log('view_rate_2',subset.viewed.mean())
print('Median hours to view',(subset.view-subset.start).median(),'purchases before view',subset.before.sum())
# %% Inspect offer 3 timing | Время реакции на предложение 3
subset = full[full.campaign==3]
log('view_rate_3',subset.viewed.mean())
print('Median hours to view',(subset.view-subset.start).median(),'purchases before view',subset.before.sum())
# %% Inspect offer 4 timing | Время реакции на предложение 4
subset = full[full.campaign==4]
log('view_rate_4',subset.viewed.mean())
print('Median hours to view',(subset.view-subset.start).median(),'purchases before view',subset.before.sum())
# %% Inspect offer 5 timing | Время реакции на предложение 5
subset = full[full.campaign==5]
log('view_rate_5',subset.viewed.mean())
print('Median hours to view',(subset.view-subset.start).median(),'purchases before view',subset.before.sum())
# %% Inspect offer 6 timing | Время реакции на предложение 6
subset = full[full.campaign==6]
log('view_rate_6',subset.viewed.mean())
print('Median hours to view',(subset.view-subset.start).median(),'purchases before view',subset.before.sum())
# %% Inspect offer 7 timing | Время реакции на предложение 7
subset = full[full.campaign==7]
log('view_rate_7',subset.viewed.mean())
print('Median hours to view',(subset.view-subset.start).median(),'purchases before view',subset.before.sum())
# %% Inspect offer 8 timing | Время реакции на предложение 8
subset = full[full.campaign==8]
log('view_rate_8',subset.viewed.mean())
print('Median hours to view',(subset.view-subset.start).median(),'purchases before view',subset.before.sum())
# %% Inspect offer 9 timing | Время реакции на предложение 9
subset = full[full.campaign==9]
log('view_rate_9',subset.viewed.mean())
print('Median hours to view',(subset.view-subset.start).median(),'purchases before view',subset.before.sum())
# %% Inspect offer 10 timing | Время реакции на предложение 10
subset = full[full.campaign==10]
log('view_rate_10',subset.viewed.mean())
print('Median hours to view',(subset.view-subset.start).median(),'purchases before view',subset.before.sum())
# %% Estimate recorded rewards | Номинал вознаграждений
log('reward_units',full.loc[full.completed,'reward'].sum())
# %% Separate informational offers | Исключение информационных рассылок
model = full[full.offer_type!='informational'].copy()
print(model.groupby('start').completed.agg(['size','mean']))
# %% Use pre-delivery transactions | Покупки строго до рассылки
def history(start):
    past = sales[sales.time<start].groupby('customer_id').amount.agg(['size','sum'])
    frame = model[model.start==start].join(past,on='customer_id')
    frame[['size','sum']] = frame[['size','sum']].fillna(0)
    return frame
data = pd.concat([history(t) for t in sorted(model.start.unique())])
print(data.groupby('start')['size'].mean())
# %% Reserve the last wave | Резерв последней волны
times = sorted(data.start.unique())
fit = data.end<=336
val = (data.start==336) & (data.end<=times[-1])
hold = data.start==times[-1]
print(fit.sum(),val.sum(),hold.sum())
# %% Define available features | Признаки на момент отправки
basic = ['difficulty','reward','duration','web','mobile','social']
extended = basic+['size','sum']
y = data.completed.astype(int)
trials = {}
# %% Measure temporal AUC | Оценка по времени
def test(name,cols,est):
    trials[name] = cols,est
    p = est.fit(data.loc[fit,cols],y[fit]).predict_proba(data.loc[val,cols])[:,1]
    log(name,roc_auc_score(y[val],p))
def lr(c=1):
    return make_pipeline(StandardScaler(),LogisticRegression(C=c))
# %% Offer terms | Условия
test('terms',basic,lr())
# %% History alone | История
test('history',['size','sum'],lr())
# %% Add spending | Сумма покупок
test('spend',basic+['sum'],lr())
# %% Add frequency | Частота
test('frequency',basic+['size'],lr())
# %% Combine customer signals | Совместная модель
test('both',extended,lr())
# %% Stronger penalty | Усиление штрафа
test('penalty',extended,lr(.01))
# %% Boost with 4 leaves | Бустинг с 4 листьями
test('boost4',extended,HistGradientBoostingClassifier(max_leaf_nodes=4,max_iter=60,random_state=4))
# %% Boost with 8 leaves | Бустинг с 8 листьями
test('boost8',extended,HistGradientBoostingClassifier(max_leaf_nodes=8,max_iter=60,random_state=4))
# %% Boost with 16 leaves | Бустинг с 16 листьями
test('boost16',extended,HistGradientBoostingClassifier(max_leaf_nodes=16,max_iter=60,random_state=4))
# %% Boost with 32 leaves | Бустинг с 32 листьями
test('boost32',extended,HistGradientBoostingClassifier(max_leaf_nodes=32,max_iter=60,random_state=4))
# %% Choose the validation leader | Выбор модели
best = max(trials,key=scores.get)
cols,est = trials[best]
print(best)
# %% Predict the last wave | Прогноз последней волны
p = est.fit(data.loc[data.end<=times[-1],cols],y[data.end<=times[-1]]).predict_proba(data.loc[hold,cols])[:,1]
log('holdout',roc_auc_score(y[hold],p))
# %% Review probability bands | Калибровка
print(y[hold].groupby(pd.cut(p,5),observed=True).agg(['size','mean']))
# %% Export aggregate funnel | Экспорт воронки
funnel('campaign').to_csv(out/'funnel.csv')
db.close()
# %% Save the experiment log | Сохранение журнала
(out/'trials.json').write_text(json.dumps(scores,indent=2)+'\n')
print(len(scores))
