
# =====================================================================================================================
#                                          DATA IMPORTS AND FACTOR CONSTRUCTION 
# =====================================================================================================================


import wrds
import pandas as pd
import pandas_datareader.data as web


# ========================================
# Pulling Tech Names from the Russell 3000
# ========================================

def get_tech_tickers(filepath):
    holdings = pd.read_csv(filepath, skiprows=9)
    tech = holdings[holdings['Sector'] == 'Information Technology']
    tickers = tech['Ticker'].dropna().tolist()
    tickers = [t.strip().replace('.', '-') for t in tickers if isinstance(t, str)]
    return tickers

tech_tickers = get_tech_tickers('IWV_holdings.csv')


# ===========================================
# Querying Stock Data and Calculating Returns
# ===========================================

# Pulls stock price & volume data from WRDS
def download_stock_data(tickers, db, start_date='2014-01-01', end_date='2026-04-01'):

    # Map tickers to PERMNOs via CRSP name table
    ticker_str = ', '.join([f"'{t}'" for t in tickers])
    mapping = db.raw_sql(f"""
        SELECT DISTINCT ON (ticker) ticker, permno
        FROM crsp.msenames
        WHERE ticker IN ({ticker_str})
        AND namedt <= '{end_date}'
        AND (nameendt >= '{start_date}' OR nameendt IS NULL)
        ORDER BY ticker, nameendt DESC NULLS FIRST
    """)

    permnos = mapping['permno'].unique().tolist()
    permno_str = ', '.join([str(p) for p in permnos])

    # Pull daily price, volume, return, and shares outstanding from CRSP
    raw = db.raw_sql(f"""
        SELECT permno, date, prc, vol, ret, shrout
        FROM crsp.dsf
        WHERE permno IN ({permno_str})
        AND date >= '{start_date}'
        AND date <= '{end_date}'
    """)

    raw['date'] = pd.to_datetime(raw['date'])
    raw['prc'] = raw['prc'].abs()
    raw['mktcap'] = raw['prc'] * raw['shrout'] * 1000

    raw = raw.merge(mapping.drop_duplicates('permno'), on='permno', how='left')

    close   = raw.pivot(index='date', columns='ticker', values='prc')
    volume  = raw.pivot(index='date', columns='ticker', values='vol')
    returns = raw.pivot(index='date', columns='ticker', values='ret')
    mktcap  = raw.pivot(index='date', columns='ticker', values='mktcap')

    print(f"Successfully downloaded: {close.shape[1]} stocks")
    return close, volume, returns, mktcap, mapping

# Calculates daily returns
def build_returns_df(returns_df, min_history=273):
    valid_counts = returns_df.count()
    sufficient = valid_counts[valid_counts >= min_history].index
    returns_df = returns_df[sufficient]
    returns_df = returns_df.ffill(limit=2)
    print(f"Final universe: {len(returns_df.columns)} stocks with >= {min_history} days")
    return returns_df

# Pulls idiosyncratic returns for all tickers in a single query
def fetch_all_returns(mapping, db, start='2014-01-01', end='2026-04-01'):
    permnos = mapping['permno'].unique().tolist()
    permno_str = ', '.join([str(p) for p in permnos])

    raw = db.raw_sql(f"""
        SELECT permno, date, ret
        FROM crsp.dsf
        WHERE permno IN ({permno_str})
        AND date >= '{start}'
        AND date <= '{end}'
    """)

    raw['date'] = pd.to_datetime(raw['date'])
    raw = raw.merge(mapping[['permno', 'ticker']], on='permno', how='left')
    returns_df = raw.pivot(index='date', columns='ticker', values='ret')
    return returns_df


# =====================
# Running the Functions
# =====================

db = wrds.Connection()
close, volume, returns_df, mktcap_df, mapping = download_stock_data(tech_tickers, db)
returns_df = build_returns_df(returns_df)
volume_df = volume[returns_df.columns].loc[returns_df.index]
dollar_volume_df = (close * volume)[returns_df.columns].loc[returns_df.index]
mktcap_df = mktcap_df[returns_df.columns].loc[returns_df.index]
stock_returns_df = fetch_all_returns(mapping, db)
db.close()

# Exporting
stock_returns_df.to_csv('stock_returns.csv')


# ===================
# Fama-French Factors
# ===================

# Fama-French 5 factors
ff_5 = web.DataReader('F-F_Research_Data_5_Factors_2x3_daily', 'famafrench',
    start='2014-01-01', end='2026-04-01')[0]
ff_5 = ff_5 / 100
ff_5.index = pd.to_datetime(ff_5.index)

# Fama-French Momentum
ff_mom = web.DataReader('F-F_Momentum_Factor_daily', 'famafrench',
    start='2014-01-01', end='2026-04-01')[0]
ff_mom = ff_mom / 100
ff_mom.index = pd.to_datetime(ff_mom.index)

fama_french = ff_5.join(ff_mom, how='inner')
print(fama_french.columns.tolist())
print(fama_french.shape)


# ============================
# Momentum Factor Construction
# ============================

def construct_momentum_factor(returns_df, lookback=252, skip=21):
    """
    Long past winners, short past losers
    Lookback: days to calculate momentum (252 = ~1 year)
    Skip: days to skip at end (21 = ~1 month)
    """
    momentum_scores = pd.DataFrame(index=returns_df.index, columns=returns_df.columns)
    
    for i in range(lookback + skip, len(returns_df)):
        window_returns = returns_df.iloc[i-lookback-skip:i-skip]
        cum_returns = (1 + window_returns).prod() - 1
        momentum_scores.iloc[i] = cum_returns
    
    momentum_factor = pd.Series(index=returns_df.index, dtype=float)
    
    for i in range(lookback + skip, len(returns_df)):
        scores = momentum_scores.iloc[i].dropna()
        
        if len(scores) > 10:
            ranks = scores.rank(pct=True)
            winners = ranks[ranks >= 0.7].index
            losers = ranks[ranks <= 0.3].index

            winner_ret = returns_df.iloc[i][winners].mean()
            loser_ret = returns_df.iloc[i][losers].mean()
            
            momentum_factor.iloc[i] = winner_ret - loser_ret
    
    return momentum_factor

momentum_factor = construct_momentum_factor(returns_df)


# =============================
# Liquidity Factor Construction
# =============================

def construct_liquidity_factor(returns_df, dollar_volume_df, lookback=20, skip=1):
    """
    Long high-liquidity, short low-liquidity stocks
    Uses 20-day rolling average dollar volume as the liquidity measure
    """
    liquidity_scores = dollar_volume_df.rolling(window=lookback).mean().shift(skip)
    
    liquidity_factor = pd.Series(index=returns_df.index, dtype=float)
    
    for i in range(lookback + skip, len(returns_df)):
        scores = liquidity_scores.iloc[i].dropna()
        
        if len(scores) > 10:
            ranks = scores.rank(pct=True)
            high_liq = ranks[ranks >= 0.7].index
            low_liq = ranks[ranks <= 0.3].index
            
            high_ret = returns_df.iloc[i][high_liq].mean()
            low_ret = returns_df.iloc[i][low_liq].mean()
            
            liquidity_factor.iloc[i] = high_ret - low_ret
    
    return liquidity_factor

liquidity_factor = construct_liquidity_factor(returns_df, dollar_volume_df)


# =======================================
# Short-term Reversal Factor Construction
# =======================================

def construct_reversal_factor(returns_df, lookback=20, skip=1):
    """
    Long past losers, short past winners
    Uses 20-day cumulative returns as the reversal signal
    """
    reversal_scores = pd.DataFrame(index=returns_df.index, columns=returns_df.columns)
    
    for i in range(lookback + skip, len(returns_df)):
        window_returns = returns_df.iloc[i-lookback-skip:i-skip]
        cum_returns = (1 + window_returns).prod() - 1
        reversal_scores.iloc[i] = cum_returns
    
    reversal_factor = pd.Series(index=returns_df.index, dtype=float)
    
    for i in range(lookback + skip, len(returns_df)):
        scores = reversal_scores.iloc[i].dropna()
        
        if len(scores) > 10:
            ranks = scores.rank(pct=True)
            past_losers = ranks[ranks <= 0.3].index
            past_winners = ranks[ranks >= 0.7].index
            
            loser_ret = returns_df.iloc[i][past_losers].mean()
            winner_ret = returns_df.iloc[i][past_winners].mean()
            
            reversal_factor.iloc[i] = loser_ret - winner_ret
    
    return reversal_factor

reversal_factor = construct_reversal_factor(returns_df)


# ==============================
# Volatility Factor Construction
# ==============================

def construct_volatility_factor(returns_df, lookback=60, skip=1):
    """
    Long low-vol, short high-vol stocks
    Uses 60-day rolling standard deviation as the volatility measure
    """
    vol_scores = returns_df.rolling(window=lookback).std().shift(skip)
    
    volatility_factor = pd.Series(index=returns_df.index, dtype=float)
    
    for i in range(lookback + skip, len(returns_df)):
        scores = vol_scores.iloc[i].dropna()
        
        if len(scores) > 10:
            ranks = scores.rank(pct=True)
            low_vol = ranks[ranks <= 0.3].index
            high_vol = ranks[ranks >= 0.7].index
            
            low_ret = returns_df.iloc[i][low_vol].mean()
            high_ret = returns_df.iloc[i][high_vol].mean()
            
            volatility_factor.iloc[i] = low_ret - high_ret
    
    return volatility_factor

volatility_factor = construct_volatility_factor(returns_df)


# ========================
# Tech Factor Construction
# ========================

tech_factor = returns_df.mean(axis=1)
tech_excess = tech_factor.reindex(fama_french.index).subtract(fama_french['RF']).dropna()


# ===================================
# Creating a dataframe of all factors
# ===================================

custom_factors = pd.DataFrame({
    'Mom-Tech': momentum_factor,
    'Reversal': reversal_factor,
    'Volatility': volatility_factor,
    'Liquidity': liquidity_factor,
})

all_factors = fama_french.join(custom_factors, how='inner')
all_factors['IWV-Tech'] = tech_excess.reindex(all_factors.index)
all_factors = all_factors.dropna()

# Exporting
all_factors.to_csv('all_factors.csv')




# =====================================================================================================================
#                                            EXPLORATORY DATA ANALYSIS
# =====================================================================================================================


import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

import scipy.stats as stats
import statsmodels.api as sm
from statsmodels.robust.norms import HuberT

from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf

from scipy.optimize import minimize


stock_returns_df = pd.read_csv('stock_returns.csv', index_col=0, parse_dates=True)

all_factors = pd.read_csv('all_factors.csv', index_col=0, parse_dates=True)

factor_cols = ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA', 'Mom', 'IWV-Tech', 
    'Mom-Tech', 'Reversal', 'Volatility', 'Liquidity']


# ==================
# Summary Statistics
# ==================

plt.close('all')
fig, ax = plt.subplots(figsize=(8, 4))
ax.axis('off')

summary = all_factors[factor_cols].agg(['mean', 'median', 'std', 'min', 'max']).T
summary.columns = ['Mean', 'Median', 'SD', 'Min', 'Max']
summary = summary.round(6)

table = ax.table(cellText=summary.values, rowLabels=summary.index,
    colLabels=summary.columns, cellLoc='center', loc='center')

table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1.2, 1.5)

ax.set_title('Figure 1: Descriptive Statistics', fontsize=16, pad=40)
plt.tight_layout()
plt.show()


# =========================
# Exploratory Data Analysis
# =========================

# Fama-French Factor Returns
ff_cols = ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA', 'Mom']

plt.close('all')
plt.figure(figsize=(12, 8))
for col in ff_cols:
    cum_ret = (1 + all_factors[col]).cumprod() - 1
    plt.plot(all_factors.index, cum_ret, label=col)

plt.title('Figure 2: Cumulative Fama-French Factor Returns', fontsize=16)
plt.xlabel('Date')
plt.ylabel('Cumulative Return')
plt.legend()
plt.tight_layout()
plt.show()

# Custom Factor Returns
custom_cols = ['IWV-Tech', 'Mom-Tech', 'Reversal', 'Volatility', 'Liquidity']

plt.close('all')
plt.figure(figsize=(12, 8))
for col in custom_cols:
    cum_ret = (1 + all_factors[col]).cumprod() - 1
    plt.plot(all_factors.index, cum_ret, label=col)

plt.title('Figure 3: Cumulative Custom Factor Returns', fontsize=16)
plt.xlabel('Date')
plt.ylabel('Cumulative Return')
plt.legend()
plt.tight_layout()
plt.show()

# Correlation Matrix
plt.close('all')
plt.figure(figsize=(10, 8))
corr = all_factors[factor_cols].corr()

mask = np.tril(np.ones_like(corr, dtype=bool), k=-1)

sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
    center=0, vmin=-1, vmax=1, square=True)
plt.title('Figure 4: Factor Correlation Matrix', fontsize=16)
plt.tight_layout()
plt.show()




# =====================================================================================================================
#                                          GRAM-SCHMIDT AND ROBUST REGRESSION
# =====================================================================================================================


# ==============
# Splitting Data
# ==============

def split_data(ticker, stock_returns_df, all_factors, train_pct=0.70, val_pct=0.15):
    if ticker not in stock_returns_df.columns:
        print(f"{ticker} not found in returns data, skipping.")
        return None

    stock_returns = stock_returns_df[ticker].dropna()

    df = all_factors.copy()
    df['Stock_Excess'] = stock_returns.reindex(df.index) - df['RF']
    df = df.drop(columns=['RF'])
    df = df.dropna()

    train_end = int(len(df) * train_pct)
    val_end = int(len(df) * (train_pct + val_pct))

    train = df.iloc[:train_end]
    val = df.iloc[train_end:val_end]
    test = df.iloc[val_end:]

    return train, val, test


# =============================================
# Orthogonalizing the Features via Gram-Schmidt
# =============================================

def orthogonalize_factors(train, val, test, factor_cols):
    """
    Sequentially orthogonalizes factors using OLS residuals.
    Projection coefficients are fit on train only, then applied to val & test.
    The first factor is kept as-is; each subsequent factor is residualized
    against all preceding orthogonalized factors.
    """
    train_orth = train.copy()
    val_orth = val.copy()
    test_orth = test.copy()

    for i in range(1, len(factor_cols)):
        target = factor_cols[i]
        predictors = factor_cols[:i]

        X_train = sm.add_constant(train_orth[predictors])
        projection = sm.OLS(train_orth[target], X_train).fit()

        train_orth[target] = projection.resid
        val_orth[target] = val_orth[target] - projection.predict(sm.add_constant(val_orth[predictors]))
        test_orth[target] = test_orth[target] - projection.predict(sm.add_constant(test_orth[predictors]))

    return train_orth, val_orth, test_orth


# =====================================
# Running the Split & Orthogonalization
# =====================================

MIN_HISTORY_DAYS = 1008  # Approximately four years of trading data

tickers = [
    col for col in stock_returns_df.columns
    if stock_returns_df[col].count() >= MIN_HISTORY_DAYS
]
print(f"Stock universe after filtering: {len(tickers)} tickers")

splits = {}
for t in tickers:
    data = split_data(t, stock_returns_df, all_factors)
    if data is not None:
        train, val, test = data
        train, val, test = orthogonalize_factors(train, val, test, factor_cols)
        splits[t] = (train, val, test)


# ===================
# Regression Analysis
# ===================

def run_regression(ticker, train, val, test):
    y_train = train['Stock_Excess']
    X_train = sm.add_constant(train[factor_cols])

    ols_model = sm.OLS(y_train, X_train).fit()
    rlm_model = sm.RLM(y_train, X_train, M=HuberT()).fit()

    X_val = sm.add_constant(val[factor_cols])
    X_test = sm.add_constant(test[factor_cols])

    resid_val = val['Stock_Excess'] - rlm_model.predict(X_val)
    resid_test = test['Stock_Excess'] - rlm_model.predict(X_test)

    # label = f" TICKER: {ticker} "
    # print(label.center(80, '='))
    # print(ols_model.summary())

    return ols_model, rlm_model, resid_val, resid_test

# Running Regression
regression_results = {}
for t, (train, val, test) in splits.items():
    ols_model, rlm_model, resid_val, resid_test = run_regression(t, train, val, test)
    regression_results[t] = (ols_model, rlm_model, train, val, test, resid_val, resid_test)


# ===========================
# Expanding Window Validation
# ===========================

def run_validation(train, ticker, min_train=504, step=21):
    fold_results = []
    n = len(train)

    for train_end in range(min_train, n - step + 1, step):
        fold_train = train.iloc[:train_end]
        fold_test = train.iloc[train_end:train_end + step]

        y_fold_train = fold_train['Stock_Excess']
        X_fold_train = sm.add_constant(fold_train[factor_cols])
        y_fold_test = fold_test['Stock_Excess']
        X_fold_test = sm.add_constant(fold_test[factor_cols])

        fold_model = sm.OLS(y_fold_train, X_fold_train).fit()
        y_pred = fold_model.predict(X_fold_test)

        ss_res = ((y_fold_test - y_pred) ** 2).sum()
        ss_tot = ((y_fold_test - y_fold_test.mean()) ** 2).sum()
        oos_r2 = 1 - ss_res / ss_tot

        fold_results.append({
            'train_end': train.index[train_end - 1],
            'test_start': fold_test.index[0],
            'test_end': fold_test.index[-1],
            'oos_r2': oos_r2,
            'betas': dict(zip(factor_cols, fold_model.params[1:]))
        })

    wf_results = pd.DataFrame(fold_results).set_index('train_end')
    betas_df = pd.DataFrame(wf_results['betas'].tolist(), index=wf_results.index)

    beta_stability = pd.DataFrame({
        'mean': betas_df.mean(),
        'std': betas_df.std(),
        'cv': (betas_df.std() / betas_df.mean().abs()).round(4)
    })

    return wf_results, betas_df, beta_stability

# Running Validation
validation_results = {}
for t, (train, val, test) in splits.items():
    wf_results, betas_df, beta_stability = run_validation(train, t)
    validation_results[t] = (wf_results, betas_df, beta_stability)




# =====================================================================================================================
#                                               PCA AND ELASTIC NET MODEL
# =====================================================================================================================


# ============================
# BLOCK 0 — IMPORTS + SETTINGS
# ============================

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.decomposition import PCA
from sklearn.linear_model import ElasticNetCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit

from scipy.optimize import minimize
from joblib import Parallel, delayed
from itertools import product as iproduct
from statsmodels.tsa.stattools import adfuller

plt.style.use("seaborn-v0_8-darkgrid")

RANDOM_STATE = 42

FACTOR_COLS = [
    "Mkt-RF", "SMB", "HML", "RMW", "CMA",
    "Mom", "Mom-Tech", "Reversal",
    "Volatility", "Liquidity", "IWV-Tech"
]

DT = 1 / 252
COST_BPS = 5


# ===========================
# BLOCK 1 — LOAD + ALIGN CSVs
# ===========================

def load_data(returns_path="stock_returns.csv", factors_path="all_factors.csv"):
    returns_raw = pd.read_csv(returns_path, index_col=0, parse_dates=True)
    factors_raw = pd.read_csv(factors_path, index_col=0, parse_dates=True)

    common_idx = returns_raw.index.intersection(factors_raw.index)

    returns = returns_raw.loc[common_idx].sort_index()
    factors = factors_raw.loc[common_idx].sort_index()

    return returns, factors, common_idx


returns, factors, common_idx = load_data()

X_all = factors[FACTOR_COLS].values

T = len(common_idx)
cut = int(T * 0.80)

train_ix = common_idx[:cut]
test_ix = common_idx[cut:]

X_train_raw = X_all[:cut]
X_test_raw = X_all[cut:]

RF_train = factors.loc[train_ix, "RF"].values
RF_test = factors.loc[test_ix, "RF"].values

tickers_all = returns.columns.tolist()

print(f"Aligned days: {len(common_idx)}")
print(f"Tickers: {returns.shape[1]}")
print(f"Range: {common_idx[0].date()} -> {common_idx[-1].date()}")
print(f"Train: {train_ix[0].date()} -> {train_ix[-1].date()} ({cut} days)")
print(f"Test : {test_ix[0].date()} -> {test_ix[-1].date()} ({T-cut} days)")


# ==============================
# BLOCK 2 — RAW ELASTICNET MODEL
# ==============================

tscv = TimeSeriesSplit(n_splits=3)
l1_ratios = [0.1, 0.5, 1.0]


def fit_raw_elasticnet(ticker, y_full):
    y_train_raw = y_full[:cut]
    valid_train = ~np.isnan(y_train_raw)

    if valid_train.sum() < cut * 0.80:
        return ticker, None

    y_train = y_train_raw[valid_train] - RF_train[valid_train]
    X_train = X_train_raw[valid_train]

    scaler = StandardScaler()
    Xs_train = scaler.fit_transform(X_train)

    enet = ElasticNetCV(
        l1_ratio=l1_ratios,
        cv=tscv,
        max_iter=2000,
        n_jobs=1,
        fit_intercept=True
    )

    enet.fit(Xs_train, y_train)

    raw_coef = enet.coef_ / scaler.scale_
    intercept = enet.intercept_ - (scaler.mean_ / scaler.scale_) @ enet.coef_

    y_hat_train = X_train @ raw_coef + intercept
    resid_train = y_train - y_hat_train

    y_test_raw = y_full[cut:]
    valid_test = ~np.isnan(y_test_raw)

    y_test = y_test_raw[valid_test] - RF_test[valid_test]
    X_test = X_test_raw[valid_test]

    y_hat_test = X_test @ raw_coef + intercept
    resid_test = y_test - y_hat_test

    return ticker, {
        "coef": raw_coef,
        "intercept": intercept,
        "alpha_reg": enet.alpha_,
        "l1_ratio": enet.l1_ratio_,
        "n_nonzero": int((raw_coef != 0).sum()),
        "resid_train": resid_train,
        "resid_test": resid_test,
        "valid_train": valid_train,
        "valid_test": valid_test
    }


print("Fitting raw-factor ElasticNet...")
raw_out = Parallel(n_jobs=4, prefer="threads")(
    delayed(fit_raw_elasticnet)(t, returns[t].values)
    for t in tickers_all
)

en_results_raw = {t: r for t, r in raw_out if r is not None}
print(f"Raw fitted: {len(en_results_raw)} / {len(tickers_all)}")


# ==============================
# BLOCK 3 — PCA ELASTICNET MODEL
# ==============================

VARIANCE_THRESHOLD = 0.95

scaler_pca = StandardScaler()
Xs_train = scaler_pca.fit_transform(X_train_raw)
Xs_test = scaler_pca.transform(X_test_raw)

pca_full = PCA(n_components=len(FACTOR_COLS))
pca_full.fit(Xs_train)

cum_var = np.cumsum(pca_full.explained_variance_ratio_)
n_components = int(np.searchsorted(cum_var, VARIANCE_THRESHOLD) + 1)

print(f"PCs kept: {n_components}")
print(f"Variance explained: {cum_var[n_components-1]:.3%}")

pca = PCA(n_components=n_components, whiten=True)
Z_train = pca.fit_transform(Xs_train)
Z_test = pca.transform(Xs_test)


def fit_pca_elasticnet(ticker, y_full, Ztr=Z_train, Zte=Z_test):
    y_train_raw = y_full[:cut]
    valid_train = ~np.isnan(y_train_raw)

    if valid_train.sum() < cut * 0.80:
        return ticker, None

    y_train = y_train_raw[valid_train] - RF_train[valid_train]
    Z_train_valid = Ztr[valid_train]

    enet = ElasticNetCV(
        l1_ratio=l1_ratios,
        cv=tscv,
        max_iter=2000,
        n_jobs=1,
        fit_intercept=True
    )

    enet.fit(Z_train_valid, y_train)

    resid_train = y_train - enet.predict(Z_train_valid)

    y_test_raw = y_full[cut:]
    valid_test = ~np.isnan(y_test_raw)

    if valid_test.sum() == 0:
        return ticker, None

    y_test = y_test_raw[valid_test] - RF_test[valid_test]
    Z_test_valid = Zte[valid_test]

    resid_test = y_test - enet.predict(Z_test_valid)

    return ticker, {
        "coef": enet.coef_,
        "intercept": enet.intercept_,
        "alpha_reg": enet.alpha_,
        "l1_ratio": enet.l1_ratio_,
        "n_nonzero": int((enet.coef_ != 0).sum()),
        "resid_train": resid_train,
        "resid_test": resid_test,
        "valid_train": valid_train,
        "valid_test": valid_test
    }

print("Fitting PCA-ElasticNet...")
pca_out = Parallel(n_jobs=4, prefer="threads")(
    delayed(fit_pca_elasticnet)(t, returns[t].values)
    for t in tickers_all
)

en_results_pca = {t: r for t, r in pca_out if r is not None}
print(f"PCA fitted: {len(en_results_pca)} / {len(tickers_all)}")




# =====================================================================================================================
#                                                 MODEL DIAGNOSTICS
# =====================================================================================================================


# =================
# Diagnostics Setup
# =================

ols_model, rlm_model, train, val, test, resid_val, resid_test = regression_results['AAPL']

influence = ols_model.get_influence()
stud_res = influence.resid_studentized_external
y_hat = ols_model.fittedvalues


# =================
# Residual Analysis
# =================

plt.close('all')
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle('Figure 6: Residual Diagnostic Plots (AAPL)', fontsize=16)

# QQ Plot
stats.probplot(stud_res, dist='norm', plot=axes[0, 0])
axes[0, 0].set_title('Quantile Plot')

# Histogram
axes[0, 1].hist(stud_res, bins=30, edgecolor='black')
axes[0, 1].set_title('Histogram')
axes[0, 1].set_xlabel('Studentized Deleted Residuals')

# Residuals vs Fitted
axes[1, 0].scatter(y_hat, stud_res, alpha=0.3, s=5)
axes[1, 0].axhline(y=0, color='black', linestyle='--')
axes[1, 0].set_title('Residuals vs Fitted')
axes[1, 0].set_xlabel('Fitted Values')
axes[1, 0].set_ylabel('Studentized Deleted Residuals')

# Residuals over Time
axes[1, 1].plot(train.index, stud_res, alpha=0.5, linewidth=0.5)
axes[1, 1].axhline(y=0, color='black', linestyle='--')
axes[1, 1].set_title('Residuals over Time')
axes[1, 1].set_xlabel('Date')
axes[1, 1].set_ylabel('Studentized Deleted Residuals')

plt.tight_layout()
plt.show()


# =========================
# Factor vs. Residual Plots
# =========================

plt.close('all')
fig, axes = plt.subplots(2, 3, figsize=(14, 10))
fig.suptitle('Residuals vs. Fama-French Factors (AAPL)', fontsize=16)

ff_cols = ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA', 'Mom']

for idx, col in enumerate(ff_cols):
    row = idx // 3
    col_idx = idx % 3
    axes[row, col_idx].scatter(train[col], stud_res, alpha=0.3, s=5)
    axes[row, col_idx].axhline(y=0, color='black', linestyle='--')
    axes[row, col_idx].set_title(f'Residuals vs {col}')
    axes[row, col_idx].set_xlabel(col)
    axes[row, col_idx].set_ylabel('Studentized Deleted Residuals')

plt.tight_layout()
plt.show()


plt.close('all')
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle('Residuals vs. Custom Factors (AAPL)', fontsize=16)

cust_cols = ['Mom-Tech', 'Reversal', 'Volatility', 'Liquidity']

for idx, col in enumerate(cust_cols):
    row = idx // 3
    col_idx = idx % 3
    axes[row, col_idx].scatter(train[col], stud_res, alpha=0.3, s=5)
    axes[row, col_idx].axhline(y=0, color='black', linestyle='--')
    axes[row, col_idx].set_title(f'Residuals vs {col}')
    axes[row, col_idx].set_xlabel(col)
    axes[row, col_idx].set_ylabel('Studentized Deleted Residuals')

plt.tight_layout()
plt.show()


# ====================
# Time Series Analysis
# ====================

# Autocorrelation Structure Plots
plt.close('all')
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle('Figure 7: Residual Autocorrelation (AAPL)', fontsize=16)

plot_acf(ols_model.resid, lags=40, ax=axes[0], title='ACF of Residuals')
plot_acf(ols_model.resid**2, lags=40, ax=axes[1], title='ACF of Squared Residuals')

plt.tight_layout()
plt.show()


# =====================
# Residual Stationarity
# =====================

stationarity_results = {}
for ticker, (_, rlm_model, train, val, test, resid_val, resid_test) in regression_results.items():
    X_train = rlm_model.resid.values
    adf_stat, adf_pval, _, _, _, _ = adfuller(X_train)
    stationarity_results[ticker] = {
        'adf_stat': round(adf_stat, 3),
        'adf_pval': round(adf_pval, 4),
        'stationary': adf_pval < 0.05
    }

stat_df = pd.DataFrame(stationarity_results).T
print("\nResidual Stationarity")
stationary_pct = stat_df['stationary'].astype(bool).mean()
print(f"% Stationary (p < 0.05): {stationary_pct:.1%}")
print(f"% Non-stationary:        {1 - stationary_pct:.1%}")
print("\nNon-stationary tickers:")
non_stationary = stat_df[~stat_df['stationary'].astype(bool)]
print(non_stationary.sort_values('adf_pval', ascending=False).to_string())




# =====================================================================================================================
#                                                  OU-KALMAN SIGNAL
# =====================================================================================================================


# ===========================
# BLOCK 4 — OU-KALMAN FITTING
# ===========================

DT = 1 / 252

def ou_state_space_params(kappa, sigma_x, sigma_r):
    phi = np.exp(-kappa * DT)
    Q = (sigma_x**2 / (2 * kappa)) * (1 - np.exp(-2 * kappa * DT))
    R = sigma_r**2
    return phi, Q, R


def kalman_log_likelihood(params, y):
    log_kappa, log_sx, log_sr = params

    kappa = np.exp(log_kappa)
    sx = np.exp(log_sx)
    sr = np.exp(log_sr)

    phi, Q, R = ou_state_space_params(kappa, sx, sr)

    x_f = 0.0
    P_f = sx**2 / (2 * kappa)
    ll = 0.0

    for t in range(len(y)):
        x_p = phi * x_f
        P_p = phi**2 * P_f + Q

        innov = y[t] - x_p
        S = P_p + R

        if S <= 0 or not np.isfinite(S):
            return np.inf

        ll -= 0.5 * (np.log(2 * np.pi * S) + innov**2 / S)

        K = P_p / S
        x_f = x_p + K * innov
        P_f = (1 - K) * P_p

    return -ll


def fit_ou_params(resid):
    y = np.asarray(resid)
    y = y - np.nanmean(y)

    std_y = max(np.nanstd(y), 1e-8)

    x0 = [
        np.log(2.0),
        np.log(std_y + 1e-9),
        np.log(std_y * 0.3 + 1e-9)
    ]

    bounds = [
        (np.log(0.1), np.log(500)),
        (np.log(1e-6), np.log(1.0)),
        (np.log(1e-6), np.log(1.0))
    ]

    res = minimize(
        kalman_log_likelihood,
        x0,
        args=(y,),
        method="L-BFGS-B",
        bounds=bounds
    )

    kappa = np.exp(res.x[0])
    sx = np.exp(res.x[1])
    sr = np.exp(res.x[2])

    return {
        "kappa": kappa,
        "sigma_x": sx,
        "sigma_r": sr,
        "half_life_days": np.log(2) / kappa / DT,
        "success": bool(res.success)
    }


def kalman_filter(y, phi, Q, R, x0=0.0, P0=None):
    y = np.asarray(y)
    n = len(y)

    x_filt = np.zeros(n)
    P_filt = np.zeros(n)
    z_score = np.zeros(n)

    x_f = x0
    P_f = P0 if P0 is not None else Q / (1 - phi**2 + 1e-12)

    for t in range(n):
        x_p = phi * x_f
        P_p = phi**2 * P_f + Q

        innov = y[t] - x_p
        S = P_p + R

        z_score[t] = innov / np.sqrt(S)

        K = P_p / S
        x_f = x_p + K * innov
        P_f = (1 - K) * P_p

        x_filt[t] = x_f
        P_filt[t] = P_f

    return x_filt, P_filt, z_score


def run_kalman_all(en_results, label=""):
    print(f"Fitting OU + Kalman [{label}]...")

    out = {}

    for ticker, res in en_results.items():
        rt = res["resid_train"]
        re = res["resid_test"]

        if len(rt) < 50 or len(re) < 20:
            continue

        ou = fit_ou_params(rt)

        phi, Q, R = ou_state_space_params(
            ou["kappa"],
            ou["sigma_x"],
            ou["sigma_r"]
        )

        y_train = rt - np.mean(rt)
        xf_tr, Pf_tr, z_tr = kalman_filter(y_train, phi, Q, R)

        y_test = re - np.mean(rt)
        xf_te, Pf_te, z_te = kalman_filter(
            y_test,
            phi,
            Q,
            R,
            x0=xf_tr[-1],
            P0=Pf_tr[-1]
        )

        out[ticker] = {
            "ou_params": ou,
            "phi": phi,
            "Q": Q,
            "R": R,
            "z_train": z_tr,
            "z_test": z_te,
            "resid_train": y_train,
            "resid_test": y_test,
            "valid_train": res["valid_train"],
            "valid_test": res["valid_test"]
        }

    print(f"Done: {len(out)} tickers")
    return out


kalman_raw = run_kalman_all(en_results_raw, label="Raw Factors")
kalman_pca = run_kalman_all(en_results_pca, label="PCA")

hl_raw = pd.Series({t: kr["ou_params"]["half_life_days"] for t, kr in kalman_raw.items()})
hl_pca = pd.Series({t: kr["ou_params"]["half_life_days"] for t, kr in kalman_pca.items()})

print("\nRaw half-life summary:")
print(hl_raw.describe())

print("\nPCA half-life summary:")
print(hl_pca.describe())


# ==========================
# BLOCK 6 — DEFAULT BACKTEST
# ==========================

ENTRY_Z = 1.5
EXIT_Z = 0.5
COST_BPS = 5

MIN_HALF_LIFE = 1.5
MAX_HALF_LIFE = 30.0


def apply_hl_filter(kalman_results, min_hl=MIN_HALF_LIFE, max_hl=MAX_HALF_LIFE):
    return {
        t: kr for t, kr in kalman_results.items()
        if min_hl <= kr["ou_params"].get("half_life_days", np.nan) <= max_hl
    }


valid_raw = apply_hl_filter(kalman_raw)
valid_pca = apply_hl_filter(kalman_pca)

print(f"Raw valid tickers: {len(valid_raw)} / {len(kalman_raw)}")
print(f"PCA valid tickers: {len(valid_pca)} / {len(kalman_pca)}")


def run_backtest(z, ret, entry=ENTRY_Z, exit_=EXIT_Z, cost_bps=COST_BPS, consec=2):
    n = min(len(z), len(ret))
    z = np.asarray(z[:n])
    ret = np.asarray(ret[:n])

    position = 0
    pnl = np.zeros(n)
    cost = cost_bps * 1e-4

    for t in range(n - 1):
        if np.isnan(z[t]) or np.isnan(ret[t + 1]):
            position = 0
            continue

        prev_pos = position

        if position == 0:
            if t >= consec - 1:
                long_sig = all(z[t - k] < -entry for k in range(consec))
                short_sig = all(z[t - k] > entry for k in range(consec))

                if long_sig:
                    position = 1
                elif short_sig:
                    position = -1

        elif position == 1:
            if z[t] > -exit_:
                position = 0

        elif position == -1:
            if z[t] < exit_:
                position = 0

        pnl[t] = position * ret[t + 1] - abs(position - prev_pos) * cost

    return pd.Series(pnl)


def backtest_all(valid_tickers, label=""):
    bt = {}

    for ticker, kr in valid_tickers.items():
        z_test = kr["z_test"]
        valid_test = kr["valid_test"]

        ret_full = returns[ticker].values[cut:]
        ret_test = ret_full[valid_test]

        L = min(len(z_test), len(ret_test))

        if L < 20:
            continue

        bt[ticker] = run_backtest(
            z_test[:L],
            ret_test[:L],
            entry=ENTRY_Z,
            exit_=EXIT_Z,
            cost_bps=COST_BPS,
            consec=2
        )

    print(f"[{label}] Backtested: {len(bt)} tickers")
    return bt


def portfolio_stats(bt, label=""):
    if len(bt) == 0:
        print(f"[{label}] No backtests available.")
        return pd.Series(dtype=float), pd.Series(dtype=float), 0, {}

    min_l = min(len(v) for v in bt.values())
    pnl_mat = pd.DataFrame({t: bt[t].values[:min_l] for t in bt})

    port_pnl = pnl_mat.mean(axis=1)
    port_cum = (1 + port_pnl).cumprod()

    ann_ret = port_cum.iloc[-1] ** (252 / min_l) - 1
    ann_vol = port_pnl.std() * np.sqrt(252)
    sharpe = ann_ret / ann_vol if ann_vol > 1e-9 else np.nan
    mdd = (port_cum / port_cum.cummax() - 1).min()
    n_trades = int((pnl_mat != 0).sum().sum())

    stats = {
        "Ann_Return": ann_ret,
        "Ann_Vol": ann_vol,
        "Sharpe": sharpe,
        "Max_DD": mdd,
        "N_Trades": n_trades,
        "N_Tickers": len(bt)
    }

    print(f"\n-- {label} --")
    print(f"Ann. Return : {ann_ret*100:+.2f}%")
    print(f"Ann. Vol    : {ann_vol*100:.2f}%")
    print(f"Sharpe      : {sharpe:.3f}")
    print(f"Max DD      : {mdd*100:.2f}%")
    print(f"N tickers   : {len(bt)}")

    return port_pnl, port_cum, min_l, stats


bt_raw = backtest_all(valid_raw, label="Raw Default")
bt_pca = backtest_all(valid_pca, label="PCA Default")

pnl_raw, cum_raw, len_raw, stats_raw_default = portfolio_stats(bt_raw, "Raw-Factor Portfolio")
pnl_pca, cum_pca, len_pca, stats_pca_default = portfolio_stats(bt_pca, "PCA Portfolio")


# ========================
# BLOCK 7 — TUNED BACKTEST
# ========================

BEST_ENTRY = 1.5
BEST_EXIT = 1.0
BEST_MIN_HL = 5.0
BEST_MAX_HL = 30.0
BEST_CONSEC = 2
COST_BPS = 5

valid_tuned = apply_hl_filter(
    kalman_pca,
    min_hl=BEST_MIN_HL,
    max_hl=BEST_MAX_HL
)

print(f"Tuned PCA valid tickers: {len(valid_tuned)} / {len(kalman_pca)}")

bt_tuned = {}

for ticker, kr in valid_tuned.items():
    z_test = kr["z_test"]
    valid_test = kr["valid_test"]

    ret_full = returns[ticker].values[cut:]
    ret_test = ret_full[valid_test]

    L = min(len(z_test), len(ret_test))

    if L < 20:
        continue

    bt_tuned[ticker] = run_backtest(
        z_test[:L],
        ret_test[:L],
        entry=BEST_ENTRY,
        exit_=BEST_EXIT,
        cost_bps=COST_BPS,
        consec=BEST_CONSEC
    )

pnl_tuned, cum_tuned, len_tuned, stats_tuned = portfolio_stats(
    bt_tuned,
    "Tuned PCA Portfolio"
)


# =================================
# BLOCK 7 — WALK-FORWARD VALIDATION
# =================================

def per_ticker_stats_from_pnl(pnl):
    pnl = pd.Series(pnl).dropna()

    if len(pnl) < 20:
        return {
            "Sharpe": np.nan,
            "Ann_Return": np.nan,
            "Ann_Vol": np.nan,
            "Max_DD": np.nan,
            "N_Trades": 0
        }

    cum = (1 + pnl).cumprod()
    ann_ret = cum.iloc[-1] ** (252 / len(pnl)) - 1
    ann_vol = pnl.std() * np.sqrt(252)
    sharpe = ann_ret / ann_vol if ann_vol > 1e-9 else np.nan
    mdd = (cum / cum.cummax() - 1).min()
    n_trades = int((pnl != 0).sum())

    return {
        "Sharpe": sharpe,
        "Ann_Return": ann_ret,
        "Ann_Vol": ann_vol,
        "Max_DD": mdd,
        "N_Trades": n_trades
    }


def walk_forward_eval(bt, label="", min_trades=10, min_sharpe=0.0, max_dd=-0.30):
    if len(bt) == 0:
        print(f"[{label}] No backtests.")
        return pd.Series(dtype=float), pd.Series(dtype=float), [], {}

    test_mid = min(len(v) for v in bt.values()) // 2

    selection_rows = []

    for ticker, pnl in bt.items():
        pnl_select = pd.Series(pnl.values[:test_mid])
        s = per_ticker_stats_from_pnl(pnl_select)
        s["Ticker"] = ticker
        selection_rows.append(s)

    sel_df = pd.DataFrame(selection_rows).set_index("Ticker")

    selected = sel_df[
        (sel_df["Sharpe"] > min_sharpe) &
        (sel_df["Max_DD"] > max_dd) &
        (sel_df["N_Trades"] >= min_trades)
    ].index.tolist()

    if len(selected) == 0:
        print(f"[{label}] No selected tickers.")
        return pd.Series(dtype=float), pd.Series(dtype=float), [], {}

    eval_mat = pd.DataFrame({
        t: bt[t].values[test_mid:]
        for t in selected
    })

    eval_pnl = eval_mat.mean(axis=1)
    eval_cum = (1 + eval_pnl).cumprod()

    ann_ret = eval_cum.iloc[-1] ** (252 / len(eval_pnl)) - 1
    ann_vol = eval_pnl.std() * np.sqrt(252)
    sharpe = ann_ret / ann_vol if ann_vol > 1e-9 else np.nan
    mdd = (eval_cum / eval_cum.cummax() - 1).min()

    stats = {
        "Ann_Return": ann_ret,
        "Ann_Vol": ann_vol,
        "Sharpe": sharpe,
        "Max_DD": mdd,
        "N_Tickers": len(selected),
        "Selected_Tickers": selected
    }

    print(f"\n[{label}] Walk-forward")
    print(f"Selected tickers: {len(selected)}")
    print(f"Tickers: {selected}")
    print(f"TRUE OOS Ann Return: {ann_ret*100:+.2f}%")
    print(f"TRUE OOS Ann Vol   : {ann_vol*100:.2f}%")
    print(f"TRUE OOS Sharpe    : {sharpe:.3f}")
    print(f"TRUE OOS Max DD    : {mdd*100:.2f}%")

    return eval_pnl, eval_cum, selected, stats


pnl_wf_raw, cum_wf_raw, selected_raw, stats_wf_raw = walk_forward_eval(
    bt_raw,
    label="Raw Default"
)

pnl_wf_pca, cum_wf_pca, selected_pca, stats_wf_pca = walk_forward_eval(
    bt_pca,
    label="PCA Default"
)

pnl_wf_tuned, cum_wf_tuned, selected_tuned, stats_wf_tuned = walk_forward_eval(
    bt_tuned,
    label="Tuned PCA"
)


# =========================
# BLOCK 8 — COMPARE SHARPES
# =========================

comparison_rows = []

def add_comparison(label, stats_dict):
    if stats_dict:
        comparison_rows.append({
            "Method": label,
            "Ann_Return": stats_dict.get("Ann_Return", np.nan),
            "Ann_Vol": stats_dict.get("Ann_Vol", np.nan),
            "Sharpe": stats_dict.get("Sharpe", np.nan),
            "Max_DD": stats_dict.get("Max_DD", np.nan),
            "N_Tickers": stats_dict.get("N_Tickers", np.nan),
            "N_Trades": stats_dict.get("N_Trades", np.nan)
        })

add_comparison("Raw default portfolio", stats_raw_default)
add_comparison("PCA default portfolio", stats_pca_default)
add_comparison("Tuned PCA portfolio", stats_tuned)
add_comparison("Raw walk-forward", stats_wf_raw)
add_comparison("PCA walk-forward", stats_wf_pca)
add_comparison("Tuned PCA walk-forward", stats_wf_tuned)

comparison_df = pd.DataFrame(comparison_rows)

for c in ["Ann_Return", "Ann_Vol", "Max_DD"]:
    comparison_df[c] = comparison_df[c] * 100

comparison_df = comparison_df.sort_values("Sharpe", ascending=False)

print("\n=== SHARPE COMPARISON ===")
print(comparison_df.round(3).to_string(index=False))


# =====================================================================================================================
#                                                PORTFOLIO OPTIMIZATION
# =====================================================================================================================


# ============================================================
# PORTFOLIO OPTIMIZATION
# Uses selected tuned PCA tickers if available.
# Otherwise uses all tuned PCA tickers.
# ============================================================

OPT_SOURCE = bt_tuned

if len(selected_tuned) > 0:
    opt_tickers = selected_tuned
else:
    opt_tickers = list(OPT_SOURCE.keys())

print(f"Optimization universe: {len(opt_tickers)} tickers")
print(opt_tickers)


def make_pnl_matrix(bt, tickers):
    min_l = min(len(bt[t]) for t in tickers)
    return pd.DataFrame({
        t: bt[t].values[:min_l]
        for t in tickers
    })


pnl_matrix = make_pnl_matrix(OPT_SOURCE, opt_tickers)

# Split test PnL matrix into allocation-selection half and final evaluation half.
mid = len(pnl_matrix) // 2

alloc_pnl = pnl_matrix.iloc[:mid].copy()
eval_pnl = pnl_matrix.iloc[mid:].copy()


def summarize_portfolio_pnl(port_pnl, label=""):
    port_pnl = pd.Series(port_pnl).dropna()
    cum = (1 + port_pnl).cumprod()

    ann_ret = cum.iloc[-1] ** (252 / len(port_pnl)) - 1
    ann_vol = port_pnl.std() * np.sqrt(252)
    sharpe = ann_ret / ann_vol if ann_vol > 1e-9 else np.nan
    mdd = (cum / cum.cummax() - 1).min()

    return {
        "Method": label,
        "Ann_Return": ann_ret,
        "Ann_Vol": ann_vol,
        "Sharpe": sharpe,
        "Max_DD": mdd,
        "Cum": cum,
        "PnL": port_pnl
    }


# 1. Equal weight
n = len(opt_tickers)
w_equal = np.repeat(1 / n, n)


# 2. Inverse volatility weights
vols = alloc_pnl.std().replace(0, np.nan)
inv_vol = 1 / vols
inv_vol = inv_vol.replace([np.inf, -np.inf], np.nan).fillna(0)

if inv_vol.sum() > 0:
    w_inv_vol = (inv_vol / inv_vol.sum()).values
else:
    w_inv_vol = w_equal.copy()


# 3. Sharpe-positive weighted
ticker_sharpes = []

for t in opt_tickers:
    s = per_ticker_stats_from_pnl(alloc_pnl[t])
    ticker_sharpes.append(max(s["Sharpe"], 0) if np.isfinite(s["Sharpe"]) else 0)

ticker_sharpes = np.array(ticker_sharpes)

if ticker_sharpes.sum() > 0:
    w_sharpe = ticker_sharpes / ticker_sharpes.sum()
else:
    w_sharpe = w_equal.copy()


# 4. Mean-variance max Sharpe with constraints
def portfolio_neg_sharpe(w, mu, cov):
    port_mu = w @ mu
    port_var = w @ cov @ w
    port_vol = np.sqrt(max(port_var, 1e-12))
    return -port_mu / port_vol


mu_daily = alloc_pnl.mean().values
cov_daily = alloc_pnl.cov().values

# mild covariance shrinkage for stability
diag_cov = np.diag(np.diag(cov_daily))
shrink = 0.30
cov_shrunk = (1 - shrink) * cov_daily + shrink * diag_cov

MAX_WEIGHT = 0.30

constraints = [
    {"type": "eq", "fun": lambda w: np.sum(w) - 1}
]

bounds = [(0.0, MAX_WEIGHT) for _ in opt_tickers]

x0 = w_equal.copy()

opt = minimize(
    portfolio_neg_sharpe,
    x0,
    args=(mu_daily, cov_shrunk),
    method="SLSQP",
    bounds=bounds,
    constraints=constraints,
    options={"maxiter": 1000}
)

if opt.success:
    w_mvo = opt.x
else:
    print("MVO failed, using equal weights:", opt.message)
    w_mvo = w_equal.copy()


weights_df = pd.DataFrame({
    "Ticker": opt_tickers,
    "Equal": w_equal,
    "Inv_Vol": w_inv_vol,
    "Sharpe_Weighted": w_sharpe,
    "MVO": w_mvo
}).set_index("Ticker")

print("\nTop MVO weights:")
print(weights_df.sort_values("MVO", ascending=False).head(20).round(4))


# Evaluate all weighting methods on held-out evaluation half
portfolio_results = []

weight_sets = {
    "Equal Weight": w_equal,
    "Inverse Vol": w_inv_vol,
    "Sharpe Weighted": w_sharpe,
    "MVO Max Sharpe": w_mvo
}

for label, w in weight_sets.items():
    port_pnl = eval_pnl.values @ w
    portfolio_results.append(summarize_portfolio_pnl(port_pnl, label=label))

opt_results_df = pd.DataFrame([
    {
        "Method": r["Method"],
        "Ann_Return": r["Ann_Return"] * 100,
        "Ann_Vol": r["Ann_Vol"] * 100,
        "Sharpe": r["Sharpe"],
        "Max_DD": r["Max_DD"] * 100
    }
    for r in portfolio_results
]).sort_values("Sharpe", ascending=False)

print("\n=== PORTFOLIO OPTIMIZATION RESULTS ===")
print(opt_results_df.round(3).to_string(index=False))


# ===========================
# FINAL RESULTS TABLE + PLOTS
# ===========================

# ----------------------------
# Final table
# ----------------------------

baseline_table = comparison_df.copy()
opt_table = opt_results_df.copy()

print("\n=== BASELINE / MODEL COMPARISON ===")
print(baseline_table.round(3).to_string(index=False))

print("\n=== OPTIMIZED PORTFOLIO COMPARISON ===")
print(opt_table.round(3).to_string(index=False))


# ----------------------------
# Plot 1: baseline equity curves
# ----------------------------

plt.figure(figsize=(12, 6))

if len(cum_raw) > 0:
    plt.plot(cum_raw.values, label="Raw Default")
if len(cum_pca) > 0:
    plt.plot(cum_pca.values, label="PCA Default")
if len(cum_tuned) > 0:
    plt.plot(cum_tuned.values, label="Tuned PCA")

plt.axhline(1, linestyle="--", linewidth=1)
plt.title("Baseline Equity Curves")
plt.xlabel("Test Day")
plt.ylabel("Cumulative Return")
plt.legend()
plt.tight_layout()
plt.show()


# ----------------------------
# Plot 2: walk-forward equity curves
# ----------------------------

plt.figure(figsize=(12, 6))

if len(cum_wf_raw) > 0:
    plt.plot(cum_wf_raw.values, label="Raw WF")
if len(cum_wf_pca) > 0:
    plt.plot(cum_wf_pca.values, label="PCA WF")
if len(cum_wf_tuned) > 0:
    plt.plot(cum_wf_tuned.values, label="Tuned PCA WF")

plt.axhline(1, linestyle="--", linewidth=1)
plt.title("Walk-Forward Evaluation Equity Curves")
plt.xlabel("Evaluation Day")
plt.ylabel("Cumulative Return")
plt.legend()
plt.tight_layout()
plt.show()


# ----------------------------
# Plot 3: optimized portfolio equity curves
# ----------------------------

plt.figure(figsize=(12, 6))

for r in portfolio_results:
    plt.plot(r["Cum"].values, label=f'{r["Method"]} | Sharpe={r["Sharpe"]:.2f}')

plt.axhline(1, linestyle="--", linewidth=1)
plt.title("Optimized Portfolio Equity Curves")
plt.xlabel("Held-Out Evaluation Day")
plt.ylabel("Cumulative Return")
plt.legend()
plt.tight_layout()
plt.show()


# ----------------------------
# Plot 4: MVO weights
# ----------------------------

plt.figure(figsize=(12, 5))

weights_df["MVO"].sort_values(ascending=False).head(20).plot(kind="bar")

plt.title("Top 20 MVO Portfolio Weights")
plt.xlabel("Ticker")
plt.ylabel("Weight")
plt.tight_layout()
plt.show()


# ----------------------------
# Plot 5: half-life distribution
# ----------------------------

plt.figure(figsize=(10, 5))

hl_pca.clip(0, 60).hist(bins=40)

plt.axvline(BEST_MIN_HL, linestyle="--", label="Min HL")
plt.axvline(BEST_MAX_HL, linestyle="--", label="Max HL")
plt.title("PCA OU Half-Life Distribution")
plt.xlabel("Half-Life Days, clipped at 60")
plt.ylabel("Ticker Count")
plt.legend()
plt.tight_layout()
plt.show()


# =============================
# MARKET BUY-AND-HOLD BENCHMARK
# =============================

# Option 1: Broad market excess return from Fama-French Mkt-RF + RF
market_ret = factors["Mkt-RF"].iloc[cut:] + factors["RF"].iloc[cut:]

# Option 2: Tech market proxy, if you want tech benchmark
tech_ret = factors["IWV-Tech"].iloc[cut:] + factors["RF"].iloc[cut:]


def summarize_returns(ret, label):
    ret = pd.Series(ret).dropna()
    cum = (1 + ret).cumprod()

    ann_ret = cum.iloc[-1] ** (252 / len(ret)) - 1
    ann_vol = ret.std() * np.sqrt(252)
    sharpe = ann_ret / ann_vol if ann_vol > 1e-9 else np.nan
    mdd = (cum / cum.cummax() - 1).min()

    return {
        "Method": label,
        "Ann_Return": ann_ret,
        "Ann_Vol": ann_vol,
        "Sharpe": sharpe,
        "Max_DD": mdd,
        "Cum": cum,
        "PnL": ret
    }


market_summary = summarize_returns(market_ret, "Buy & Hold Market")
tech_summary = summarize_returns(tech_ret, "Buy & Hold Tech Proxy")

benchmark_df = pd.DataFrame([
    {
        "Method": market_summary["Method"],
        "Ann_Return": market_summary["Ann_Return"] * 100,
        "Ann_Vol": market_summary["Ann_Vol"] * 100,
        "Sharpe": market_summary["Sharpe"],
        "Max_DD": market_summary["Max_DD"] * 100
    },
    {
        "Method": tech_summary["Method"],
        "Ann_Return": tech_summary["Ann_Return"] * 100,
        "Ann_Vol": tech_summary["Ann_Vol"] * 100,
        "Sharpe": tech_summary["Sharpe"],
        "Max_DD": tech_summary["Max_DD"] * 100
    }
])

print(benchmark_df.round(3).to_string(index=False))


# Add best strategy from portfolio optimization
best_strategy = portfolio_results[0]  # if sorted manually, check this
# safer: find inverse vol result
best_strategy = [r for r in portfolio_results if r["Method"] == "Inverse Vol"][0]

compare_market_df = pd.DataFrame([
    {
        "Method": "Inverse Vol Alpha Strategy",
        "Ann_Return": best_strategy["Ann_Return"] * 100,
        "Ann_Vol": best_strategy["Ann_Vol"] * 100,
        "Sharpe": best_strategy["Sharpe"],
        "Max_DD": best_strategy["Max_DD"] * 100
    },
    {
        "Method": "Buy & Hold Market",
        "Ann_Return": market_summary["Ann_Return"] * 100,
        "Ann_Vol": market_summary["Ann_Vol"] * 100,
        "Sharpe": market_summary["Sharpe"],
        "Max_DD": market_summary["Max_DD"] * 100
    },
    {
        "Method": "Buy & Hold Tech Proxy",
        "Ann_Return": tech_summary["Ann_Return"] * 100,
        "Ann_Vol": tech_summary["Ann_Vol"] * 100,
        "Sharpe": tech_summary["Sharpe"],
        "Max_DD": tech_summary["Max_DD"] * 100
    }
])

print(compare_market_df.round(3).to_string(index=False))


plt.figure(figsize=(12, 6))

plt.plot(best_strategy["Cum"].values, label=f'Inverse Vol Alpha | Sharpe={best_strategy["Sharpe"]:.2f}')
plt.plot(market_summary["Cum"].values, label=f'Market Buy & Hold | Sharpe={market_summary["Sharpe"]:.2f}')
plt.plot(tech_summary["Cum"].values, label=f'Tech Buy & Hold | Sharpe={tech_summary["Sharpe"]:.2f}')

plt.axhline(1, linestyle="--", linewidth=1)
plt.title("Alpha Strategy vs Buy-and-Hold Benchmarks")
plt.xlabel("Evaluation Day")
plt.ylabel("Cumulative Return")
plt.legend()
plt.tight_layout()
plt.show()


# ===============================
# MARKET BENCHMARK + SCALED ALPHA
# ===============================

best_strategy = [r for r in portfolio_results if r["Method"] == "Inverse Vol"][0]

alpha_pnl = pd.Series(best_strategy["PnL"]).reset_index(drop=True)
market_pnl = pd.Series(market_summary["PnL"]).reset_index(drop=True)
tech_pnl = pd.Series(tech_summary["PnL"]).reset_index(drop=True)

L = min(len(alpha_pnl), len(market_pnl), len(tech_pnl))

alpha_pnl = alpha_pnl.iloc[:L]
market_pnl = market_pnl.iloc[:L]
tech_pnl = tech_pnl.iloc[:L]

market_vol = market_pnl.std() * np.sqrt(252)
alpha_vol = alpha_pnl.std() * np.sqrt(252)

leverage_to_market_vol = market_vol / alpha_vol

alpha_scaled = alpha_pnl * leverage_to_market_vol

scaled_summary = summarize_returns(
    alpha_scaled,
    f"Alpha Scaled to Market Vol ({leverage_to_market_vol:.1f}x)"
)

market_compare_df = pd.DataFrame([
    {
        "Method": "Buy & Hold Market",
        "Ann_Return": market_summary["Ann_Return"] * 100,
        "Ann_Vol": market_summary["Ann_Vol"] * 100,
        "Sharpe": market_summary["Sharpe"],
        "Max_DD": market_summary["Max_DD"] * 100
    },
    {
        "Method": "Buy & Hold Tech Proxy",
        "Ann_Return": tech_summary["Ann_Return"] * 100,
        "Ann_Vol": tech_summary["Ann_Vol"] * 100,
        "Sharpe": tech_summary["Sharpe"],
        "Max_DD": tech_summary["Max_DD"] * 100
    },
    {
        "Method": "Inverse Vol Alpha",
        "Ann_Return": best_strategy["Ann_Return"] * 100,
        "Ann_Vol": best_strategy["Ann_Vol"] * 100,
        "Sharpe": best_strategy["Sharpe"],
        "Max_DD": best_strategy["Max_DD"] * 100
    },
    {
        "Method": scaled_summary["Method"],
        "Ann_Return": scaled_summary["Ann_Return"] * 100,
        "Ann_Vol": scaled_summary["Ann_Vol"] * 100,
        "Sharpe": scaled_summary["Sharpe"],
        "Max_DD": scaled_summary["Max_DD"] * 100
    }
])

print("\n=== MARKET BENCHMARK COMPARISON ===")
print(market_compare_df.round(3).to_string(index=False))

plt.figure(figsize=(12, 6))

plt.plot((1 + market_pnl).cumprod().values,
         label=f"Market | Sharpe={market_summary['Sharpe']:.2f}")

plt.plot((1 + tech_pnl).cumprod().values,
         label=f"Tech Proxy | Sharpe={tech_summary['Sharpe']:.2f}")

plt.plot((1 + alpha_pnl).cumprod().values,
         label=f"Raw Alpha | Sharpe={best_strategy['Sharpe']:.2f}")

plt.plot((1 + alpha_scaled).cumprod().values,
         label=f"Scaled Alpha | Sharpe={scaled_summary['Sharpe']:.2f}",
         linewidth=2)

plt.axhline(1, linestyle="--", linewidth=1)
plt.title("Alpha Strategy vs Buy-and-Hold Benchmarks")
plt.xlabel("Evaluation Day")
plt.ylabel("Cumulative Return")
plt.legend()
plt.tight_layout()
plt.show()


# =======================
# REALISTIC LEVERAGE CAPS
# =======================

LEVERAGE_CAPS = sorted(set([
    1.0,
    2.0,
    min(3.0, leverage_to_market_vol),
    leverage_to_market_vol
]))

cap_results = []

plt.figure(figsize=(12, 6))

plt.plot((1 + market_pnl).cumprod().values,
         label=f"Market | Sharpe={market_summary['Sharpe']:.2f}",
         linewidth=2)

for lev in LEVERAGE_CAPS:
    pnl_lev = alpha_pnl * lev
    s = summarize_returns(pnl_lev, f"Alpha {lev:.1f}x")

    cap_results.append({
        "Method": f"Alpha {lev:.1f}x",
        "Ann_Return": s["Ann_Return"] * 100,
        "Ann_Vol": s["Ann_Vol"] * 100,
        "Sharpe": s["Sharpe"],
        "Max_DD": s["Max_DD"] * 100
    })

    plt.plot((1 + pnl_lev).cumprod().values,
             label=f"Alpha {lev:.1f}x | Sharpe={s['Sharpe']:.2f}")

cap_results_df = pd.DataFrame(cap_results)

print("\n=== REALISTIC LEVERAGE RESULTS ===")
print(cap_results_df.round(3).to_string(index=False))

plt.axhline(1, linestyle="--", linewidth=1)
plt.title("Alpha Strategy Under Realistic Leverage Levels")
plt.xlabel("Evaluation Day")
plt.ylabel("Cumulative Return")
plt.legend()
plt.tight_layout()
plt.show()


# ===============================
# VOL TARGETING WITH LEVERAGE CAP
# ===============================

def volatility_target_strategy(pnl, target_vol=0.10, lookback=20, max_leverage=3.0):
    pnl = pd.Series(pnl).reset_index(drop=True)

    rolling_vol = pnl.rolling(lookback).std() * np.sqrt(252)
    leverage_series = target_vol / (rolling_vol + 1e-8)

    leverage_series = leverage_series.shift(1)
    leverage_series = leverage_series.clip(lower=0, upper=max_leverage)
    leverage_series = leverage_series.fillna(1.0)

    targeted_pnl = pnl * leverage_series

    return targeted_pnl, leverage_series


TARGET_VOLS = [0.05, 0.08, 0.10, 0.12]
MAX_LEV = 3.0

target_vol_rows = []
target_vol_results = {}

plt.figure(figsize=(12, 6))

plt.plot((1 + market_pnl).cumprod().values,
         label=f"Market | Sharpe={market_summary['Sharpe']:.2f}",
         linewidth=2)

for tv in TARGET_VOLS:
    vt_pnl, lev_series = volatility_target_strategy(
        alpha_pnl,
        target_vol=tv,
        lookback=20,
        max_leverage=MAX_LEV
    )

    s = summarize_returns(
        vt_pnl,
        f"Alpha Vol Target {tv:.0%}, Max {MAX_LEV:.1f}x"
    )

    target_vol_results[s["Method"]] = {
        **s,
        "Leverage_Series": lev_series
    }

    target_vol_rows.append({
        "Method": s["Method"],
        "Ann_Return": s["Ann_Return"] * 100,
        "Ann_Vol": s["Ann_Vol"] * 100,
        "Sharpe": s["Sharpe"],
        "Max_DD": s["Max_DD"] * 100,
        "Avg_Lev": lev_series.mean(),
        "Max_Lev": lev_series.max()
    })

    plt.plot(s["Cum"].values,
             label=f"{tv:.0%} target | Sharpe={s['Sharpe']:.2f}")

target_vol_df = pd.DataFrame(target_vol_rows).sort_values("Sharpe", ascending=False)

print("\n=== VOLATILITY TARGETING RESULTS ===")
print(target_vol_df.round(3).to_string(index=False))

plt.axhline(1, linestyle="--", linewidth=1)
plt.title("Volatility-Targeted Alpha Strategies")
plt.xlabel("Evaluation Day")
plt.ylabel("Cumulative Return")
plt.legend()
plt.tight_layout()
plt.show()


# ===================================
# FINAL REALISTIC STRATEGY COMPARISON
# ===================================

final_rows = []

final_rows.append({
    "Method": "Buy & Hold Market",
    "Ann_Return": market_summary["Ann_Return"] * 100,
    "Ann_Vol": market_summary["Ann_Vol"] * 100,
    "Sharpe": market_summary["Sharpe"],
    "Max_DD": market_summary["Max_DD"] * 100
})

final_rows.append({
    "Method": "Buy & Hold Tech Proxy",
    "Ann_Return": tech_summary["Ann_Return"] * 100,
    "Ann_Vol": tech_summary["Ann_Vol"] * 100,
    "Sharpe": tech_summary["Sharpe"],
    "Max_DD": tech_summary["Max_DD"] * 100
})

final_rows.append({
    "Method": "Inverse Vol Alpha",
    "Ann_Return": best_strategy["Ann_Return"] * 100,
    "Ann_Vol": best_strategy["Ann_Vol"] * 100,
    "Sharpe": best_strategy["Sharpe"],
    "Max_DD": best_strategy["Max_DD"] * 100
})

final_rows.append({
    "Method": scaled_summary["Method"],
    "Ann_Return": scaled_summary["Ann_Return"] * 100,
    "Ann_Vol": scaled_summary["Ann_Vol"] * 100,
    "Sharpe": scaled_summary["Sharpe"],
    "Max_DD": scaled_summary["Max_DD"] * 100
})

best_vt = target_vol_df.iloc[0]

final_rows.append(
    best_vt[["Method", "Ann_Return", "Ann_Vol", "Sharpe", "Max_DD"]].to_dict()
)

final_comparison_df = pd.DataFrame(final_rows).sort_values("Sharpe", ascending=False)

print("\n=== FINAL REALISTIC STRATEGY COMPARISON ===")
print(final_comparison_df.round(3).to_string(index=False))


# =============================
# FINAL REALISTIC EQUITY CURVES
# =============================

best_vt_method = target_vol_df.iloc[0]["Method"]
best_vt_curve = target_vol_results[best_vt_method]["Cum"]

plt.figure(figsize=(12, 6))

plt.plot((1 + market_pnl).cumprod().values,
         label=f"Market | Sharpe={market_summary['Sharpe']:.2f}")

plt.plot((1 + tech_pnl).cumprod().values,
         label=f"Tech | Sharpe={tech_summary['Sharpe']:.2f}")

plt.plot((1 + alpha_pnl).cumprod().values,
         label=f"Raw Alpha | Sharpe={best_strategy['Sharpe']:.2f}")

plt.plot((1 + alpha_scaled).cumprod().values,
         label=f"Scaled Alpha | Sharpe={scaled_summary['Sharpe']:.2f}",
         linewidth=2)

plt.plot(best_vt_curve.values,
         label=f"Best Vol Target | Sharpe={target_vol_df.iloc[0]['Sharpe']:.2f}",
         linewidth=2)

plt.axhline(1, linestyle="--", linewidth=1)
plt.title("Final Realistic Strategy Comparison")
plt.xlabel("Evaluation Day")
plt.ylabel("Cumulative Return")
plt.legend()
plt.tight_layout()
plt.show()