from sklearn.ensemble import RandomForestRegressor

def build_model(random_state=42):
    return RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=random_state, n_jobs=-1)
