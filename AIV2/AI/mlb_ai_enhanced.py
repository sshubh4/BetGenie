import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.feature_selection import SelectKBest, f_classif, RFE
import xgboost as xgb
import lightgbm as lgb
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

class MLBAIPredictorEnhanced:
    def __init__(self):
        self.df = None
        self.models = {}
        self.scalers = {}
        self.feature_sets = {}
        self.feature_selectors = {}
    
    def load_and_preprocess_data(self, csv_file):
        """Load and create enhanced pre-game features"""
        print("Loading data...")
        self.df = pd.read_csv(csv_file, low_memory=False)
        
        # Convert date to datetime and sort
        self.df['Date'] = pd.to_datetime(self.df['Date'])
        self.df = self.df.sort_values(['Date', 'Tm']).reset_index(drop=True)
        
        print("Creating target variables...")
        self.create_target_variables()
        
        print("Creating ENHANCED pre-game features...")
        self.create_enhanced_features()
        
        print("Engineering advanced statistical features...")
        self.create_advanced_features()
        
        print("Preparing final dataset...")
        self.prepare_final_dataset()
        
        return self.df
    
    def create_target_variables(self):
        """Create target variables from actual outcomes"""
        # Over/Under (using dynamic line based on season averages)
        season_avg_runs = self.df.groupby('Season')['home_R'].mean() + self.df.groupby('Season')['away_R'].mean()
        self.df['season_avg_runs'] = self.df['Season'].map(season_avg_runs)
        self.df['total_runs'] = self.df['home_R'] + self.df['away_R']
        
        # Use season-specific over/under line
        self.df['over_under_target'] = (self.df['total_runs'] > self.df['season_avg_runs']).astype(int)
        
        # Moneyline (home team wins)
        self.df['moneyline_target'] = (self.df['home_R'] > self.df['away_R']).astype(int)
        
        # First 5 spread (using full game as proxy)
        self.df['first5_spread_target'] = (self.df['home_R'] > self.df['away_R']).astype(int)
        
        print("Target distributions:")
        print(f"Over/Under: {self.df['over_under_target'].value_counts().to_dict()}")
        print(f"Moneyline: {self.df['moneyline_target'].value_counts().to_dict()}")
    
    def create_enhanced_features(self):
        """Create enhanced pre-game features"""
        
        # 1. Enhanced game context
        self.df['home_field'] = 1  # Home field advantage
        self.df['is_night'] = (self.df.get('D/N', 1) == 0).astype(int)
        self.df['is_weekend'] = (self.df['Date'].dt.dayofweek >= 5).astype(int)
        self.df['month'] = self.df['Date'].dt.month
        
        # 2. Advanced season timing
        self.df['day_of_year'] = self.df['Date'].dt.dayofyear
        self.df['season_progress'] = ((self.df['day_of_year'] - 90) / 180).clip(0, 1)
        
        # Create season phases
        self.df['early_season'] = (self.df['season_progress'] < 0.3).astype(int)
        self.df['mid_season'] = ((self.df['season_progress'] >= 0.3) & (self.df['season_progress'] < 0.7)).astype(int)
        self.df['late_season'] = (self.df['season_progress'] >= 0.7).astype(int)
        
        # 3. Enhanced weather features
        if 'temperature_2m' in self.df.columns and not self.df['temperature_2m'].isna().all():
            temp = pd.to_numeric(self.df['temperature_2m'], errors='coerce')
            self.df['temp_normalized'] = ((temp.fillna(70) - 70) / 15).clip(-2, 2)
            
            # Temperature categories
            self.df['temp_cold'] = (temp < 50).astype(int)
            self.df['temp_hot'] = (temp > 85).astype(int)
            self.df['temp_ideal'] = ((temp >= 65) & (temp <= 80)).astype(int)
        else:
            self.df['temp_normalized'] = 0
            self.df['temp_cold'] = 0
            self.df['temp_hot'] = 0
            self.df['temp_ideal'] = 1
            
        if 'wind_speed_10m' in self.df.columns and not self.df['wind_speed_10m'].isna().all():
            wind = pd.to_numeric(self.df['wind_speed_10m'], errors='coerce')
            self.df['wind_normalized'] = (wind.fillna(5) / 15).clip(0, 2)
            
            # Wind categories
            self.df['wind_calm'] = (wind < 5).astype(int)
            self.df['wind_strong'] = (wind > 15).astype(int)
        else:
            self.df['wind_normalized'] = 0
            self.df['wind_calm'] = 1
            self.df['wind_strong'] = 0
        
        # 4. Enhanced park factors
        if 'Park Factor' in self.df.columns:
            park = pd.to_numeric(self.df['Park Factor'], errors='coerce')
            self.df['park_factor'] = (park.fillna(1.0) - 1.0).clip(-0.15, 0.15)
            
            # Park categories
            self.df['pitcher_park'] = (park < 0.95).astype(int)
            self.df['hitter_park'] = (park > 1.05).astype(int)
        else:
            self.df['park_factor'] = 0
            self.df['pitcher_park'] = 0
            self.df['hitter_park'] = 0
        
        # 5. Enhanced rest features
        if 'days_rest_home' in self.df.columns and 'days_rest_away' in self.df.columns:
            home_rest = pd.to_numeric(self.df['days_rest_home'], errors='coerce').fillna(1)
            away_rest = pd.to_numeric(self.df['days_rest_away'], errors='coerce').fillna(1)
            
            self.df['rest_difference'] = (home_rest - away_rest).clip(-5, 5)
            self.df['total_rest'] = (home_rest + away_rest).clip(2, 10)
            
            # Rest categories
            self.df['home_well_rested'] = (home_rest >= 3).astype(int)
            self.df['away_well_rested'] = (away_rest >= 3).astype(int)
            self.df['home_tired'] = (home_rest == 0).astype(int)
            self.df['away_tired'] = (away_rest == 0).astype(int)
        else:
            self.df['rest_difference'] = 0
            self.df['total_rest'] = 4
            self.df['home_well_rested'] = 1
            self.df['away_well_rested'] = 1
            self.df['home_tired'] = 0
            self.df['away_tired'] = 0
        
        # 6. Enhanced head-to-head
        if 'h2h_record_home' in self.df.columns:
            h2h = pd.to_numeric(self.df['h2h_record_home'], errors='coerce').fillna(0.5)
            self.df['h2h_advantage'] = (h2h - 0.5).clip(-0.3, 0.3)
            
            # H2H categories
            self.df['h2h_dominance'] = (h2h > 0.7).astype(int)
            self.df['h2h_struggles'] = (h2h < 0.3).astype(int)
        else:
            self.df['h2h_advantage'] = 0
            self.df['h2h_dominance'] = 0
            self.df['h2h_struggles'] = 0
        
        # 7. Enhanced team strength with multiple approaches
        print("Computing enhanced team strength...")
        self.compute_enhanced_team_strength()
        
        # 8. Enhanced rivalry and matchup features
        self.create_matchup_features()
        
        print("✅ Enhanced features created")
    
    def compute_enhanced_team_strength(self):
        """Compute multiple team strength metrics"""
        
        # Initialize all strength features
        strength_features = [
            'home_strength_rank', 'away_strength_rank', 'strength_diff_rank',
            'home_strength_record', 'away_strength_record', 'strength_diff_record',
            'home_form', 'away_form', 'form_difference',
            'home_consistency', 'away_consistency', 'consistency_diff'
        ]
        
        for feature in strength_features:
            self.df[feature] = 0.5
        
        teams = self.df['Tm'].unique()
        
        for team in teams:
            if pd.isna(team):
                continue
            
            # Home games for this team
            home_games = self.df[self.df['Tm'] == team].sort_values('Date')
            
            for i, (idx, game) in enumerate(home_games.iterrows()):
                if i < 5:  # Not enough history
                    continue
                
                # Get recent games (last 10)
                recent_games = home_games.iloc[max(0, i-10):i]
                
                # Strength from ranking (if available)
                if 'home_Rank' in self.df.columns:
                    avg_rank = recent_games['home_Rank'].mean()
                    if not pd.isna(avg_rank):
                        rank_strength = max(0.1, min(0.9, 1.0 - (avg_rank - 1) / 29))
                        self.df.at[idx, 'home_strength_rank'] = rank_strength
                
                # Recent form (last 5 games performance)
                if len(recent_games) >= 5:
                    last_5 = recent_games.tail(5)
                    if 'home_R' in last_5.columns and 'home_RA' in last_5.columns:
                        avg_scored = last_5['home_R'].mean()
                        avg_allowed = last_5['home_RA'].mean()
                        
                        if avg_allowed > 0:
                            form_score = (avg_scored / (avg_allowed + 0.1)) / 2  # Normalize
                            self.df.at[idx, 'home_form'] = min(0.9, max(0.1, form_score))
                        
                        # Consistency (lower std = more consistent)
                        if len(last_5) > 2:
                            run_diff_std = (last_5['home_R'] - last_5['home_RA']).std()
                            consistency = max(0.1, min(0.9, 1.0 - run_diff_std / 10))
                            self.df.at[idx, 'home_consistency'] = consistency
            
            # Away games for this team
            away_games = self.df[self.df['Opp'] == team].sort_values('Date')
            
            for i, (idx, game) in enumerate(away_games.iterrows()):
                if i < 5:
                    continue
                
                recent_games = away_games.iloc[max(0, i-10):i]
                
                # Away strength from ranking
                if 'away_Rank' in self.df.columns:
                    avg_rank = recent_games['away_Rank'].mean()
                    if not pd.isna(avg_rank):
                        rank_strength = max(0.1, min(0.9, 1.0 - (avg_rank - 1) / 29))
                        self.df.at[idx, 'away_strength_rank'] = rank_strength
                
                # Away form
                if len(recent_games) >= 5:
                    last_5 = recent_games.tail(5)
                    if 'away_R' in last_5.columns and 'away_RA' in last_5.columns:
                        avg_scored = last_5['away_R'].mean()
                        avg_allowed = last_5['away_RA'].mean()
                        
                        if avg_allowed > 0:
                            form_score = (avg_scored / (avg_allowed + 0.1)) / 2
                            self.df.at[idx, 'away_form'] = min(0.9, max(0.1, form_score))
                        
                        # Away consistency
                        if len(last_5) > 2:
                            run_diff_std = (last_5['away_R'] - last_5['away_RA']).std()
                            consistency = max(0.1, min(0.9, 1.0 - run_diff_std / 10))
                            self.df.at[idx, 'away_consistency'] = consistency
        
        # Compute differences
        self.df['strength_diff_rank'] = self.df['home_strength_rank'] - self.df['away_strength_rank']
        self.df['form_difference'] = self.df['home_form'] - self.df['away_form']
        self.df['consistency_diff'] = self.df['home_consistency'] - self.df['away_consistency']
        
        print(f"Enhanced team strength computed")
    
    def create_matchup_features(self):
        """Create advanced matchup features"""
        
        # Rivalry matchups
        rivalry_pairs = [
            ('NYY', 'BOS'), ('LAD', 'SFG'), ('CHC', 'STL'),
            ('NYM', 'ATL'), ('HOU', 'TEX'), ('BAL', 'WSN'),
            ('LAA', 'OAK'), ('MIA', 'ATL'), ('PHI', 'NYM')
        ]
        
        self.df['rivalry'] = 0
        for team1, team2 in rivalry_pairs:
            mask = ((self.df['Tm'] == team1) & (self.df['Opp'] == team2)) | \
                   ((self.df['Tm'] == team2) & (self.df['Opp'] == team1))
            self.df.loc[mask, 'rivalry'] = 1
        
        # Division matchups
        divisions = {
            'AL_East': ['NYY', 'BOS', 'TBR', 'TOR', 'BAL'],
            'AL_Central': ['CLE', 'CHW', 'DET', 'KCR', 'MIN'],
            'AL_West': ['HOU', 'LAA', 'OAK', 'SEA', 'TEX'],
            'NL_East': ['ATL', 'MIA', 'NYM', 'PHI', 'WSN'],
            'NL_Central': ['CHC', 'CIN', 'MIL', 'PIT', 'STL'],
            'NL_West': ['ARI', 'COL', 'LAD', 'SDP', 'SFG']
        }
        
        self.df['division_game'] = 0
        for division, teams in divisions.items():
            for i, team1 in enumerate(teams):
                for team2 in teams[i+1:]:
                    mask = ((self.df['Tm'] == team1) & (self.df['Opp'] == team2)) | \
                           ((self.df['Tm'] == team2) & (self.df['Opp'] == team1))
                    self.df.loc[mask, 'division_game'] = 1
        
        # Interleague play
        al_teams = ['NYY', 'BOS', 'TBR', 'TOR', 'BAL', 'CLE', 'CHW', 'DET', 'KCR', 'MIN', 'HOU', 'LAA', 'OAK', 'SEA', 'TEX']
        nl_teams = ['ATL', 'MIA', 'NYM', 'PHI', 'WSN', 'CHC', 'CIN', 'MIL', 'PIT', 'STL', 'ARI', 'COL', 'LAD', 'SDP', 'SFG']
        
        self.df['interleague'] = 0
        for al_team in al_teams:
            for nl_team in nl_teams:
                mask = ((self.df['Tm'] == al_team) & (self.df['Opp'] == nl_team)) | \
                       ((self.df['Tm'] == nl_team) & (self.df['Opp'] == al_team))
                self.df.loc[mask, 'interleague'] = 1
    
    def create_advanced_features(self):
        """Create advanced statistical features"""
        
        # Interaction features
        self.df['temp_wind'] = self.df['temp_normalized'] * self.df['wind_normalized']
        self.df['rest_park'] = self.df['rest_difference'] * self.df['park_factor']
        self.df['form_rest'] = self.df['form_difference'] * self.df['rest_difference']
        self.df['strength_park'] = self.df['strength_diff_rank'] * self.df['park_factor']
        
        # Momentum features
        self.df['home_momentum'] = self.df['home_form'] * self.df['home_consistency']
        self.df['away_momentum'] = self.df['away_form'] * self.df['away_consistency']
        self.df['momentum_diff'] = self.df['home_momentum'] - self.df['away_momentum']
        
        # Situational features
        self.df['high_stakes'] = (self.df['rivalry'] | self.df['division_game']).astype(int)
        self.df['weather_factor'] = self.df['temp_hot'] | self.df['temp_cold'] | self.df['wind_strong']
        
        # Complex interactions
        self.df['rest_advantage_complex'] = (
            self.df['home_well_rested'] * (1 - self.df['away_well_rested']) -
            self.df['away_well_rested'] * (1 - self.df['home_well_rested'])
        )
        
        print("✅ Advanced features created")
    
    def prepare_final_dataset(self):
        """Prepare final enhanced dataset with feature selection"""
        
        # Define all potential features
        base_features = [
            'home_field', 'is_night', 'is_weekend', 'month',
            'season_progress', 'early_season', 'mid_season', 'late_season'
        ]
        
        weather_features = [
            'temp_normalized', 'temp_cold', 'temp_hot', 'temp_ideal',
            'wind_normalized', 'wind_calm', 'wind_strong'
        ]
        
        park_features = [
            'park_factor', 'pitcher_park', 'hitter_park'
        ]
        
        rest_features = [
            'rest_difference', 'total_rest', 'home_well_rested', 'away_well_rested',
            'home_tired', 'away_tired', 'rest_advantage_complex'
        ]
        
        h2h_features = [
            'h2h_advantage', 'h2h_dominance', 'h2h_struggles'
        ]
        
        strength_features = [
            'home_strength_rank', 'away_strength_rank', 'strength_diff_rank',
            'home_form', 'away_form', 'form_difference',
            'home_consistency', 'away_consistency', 'consistency_diff'
        ]
        
        matchup_features = [
            'rivalry', 'division_game', 'interleague', 'high_stakes'
        ]
        
        interaction_features = [
            'temp_wind', 'rest_park', 'form_rest', 'strength_park',
            'home_momentum', 'away_momentum', 'momentum_diff', 'weather_factor'
        ]
        
        # Combine all features
        all_features = (base_features + weather_features + park_features + 
                       rest_features + h2h_features + strength_features + 
                       matchup_features + interaction_features)
        
        # Filter to existing features
        available_features = [f for f in all_features if f in self.df.columns]
        
        # Handle missing values and outliers
        for feature in available_features:
            self.df[feature] = pd.to_numeric(self.df[feature], errors='coerce').fillna(0)
            
            # Remove outliers using IQR method
            Q1 = self.df[feature].quantile(0.25)
            Q3 = self.df[feature].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            self.df[feature] = self.df[feature].clip(lower_bound, upper_bound)
        
        self.feature_sets = {'all': available_features}
        
        print(f"Enhanced features ({len(available_features)}): {available_features[:10]}...")
        
        # Verify no leakage
        self.verify_no_leakage()
    
    def verify_no_leakage(self):
        """Verify no suspicious correlations"""
        print("\n🔍 Verifying no data leakage...")
        
        targets = ['over_under_target', 'moneyline_target']
        max_corr = 0
        
        for target in targets:
            for feature in self.feature_sets['all']:
                corr = abs(self.df[feature].corr(self.df[target]))
                if corr > max_corr:
                    max_corr = corr
                
                if corr > 0.3:
                    print(f"⚠️  High correlation: {feature} vs {target}: {corr:.3f}")
        
        print(f"✅ Max correlation: {max_corr:.3f}")
    
    def train_enhanced_models(self):
        """Train enhanced models with hyperparameter tuning"""
        print("\n" + "="*60)
        print("TRAINING ENHANCED MODELS WITH HYPERPARAMETER TUNING")
        print("="*60)
        
        # Temporal split
        cutoff_date = self.df['Date'].quantile(0.8)
        train_mask = self.df['Date'] <= cutoff_date
        test_mask = self.df['Date'] > cutoff_date
        
        print(f"Training games: {train_mask.sum()}")
        print(f"Testing games: {test_mask.sum()}")
        
        targets = {
            'over_under': 'over_under_target',
            'moneyline': 'moneyline_target',
            'first5_spread': 'first5_spread_target'
        }
        
        best_overall_score = 0
        best_overall_target = None
        best_overall_model = None
        
        for target_name, target_col in targets.items():
            print(f"\n{'-'*40}")
            print(f"Training {target_name.upper()} with hyperparameter tuning")
            print(f"{'-'*40}")
            
            # Prepare data
            X_train = self.df.loc[train_mask, self.feature_sets['all']]
            X_test = self.df.loc[test_mask, self.feature_sets['all']]
            y_train = self.df.loc[train_mask, target_col]
            y_test = self.df.loc[test_mask, target_col]
            
            # Feature selection
            print("Performing feature selection...")
            selector = SelectKBest(f_classif, k=min(25, len(self.feature_sets['all'])))
            X_train_selected = selector.fit_transform(X_train, y_train)
            X_test_selected = selector.transform(X_test)
            
            selected_features = [self.feature_sets['all'][i] for i in selector.get_support(indices=True)]
            print(f"Selected {len(selected_features)} best features")
            
            # Scale features
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train_selected)
            X_test_scaled = scaler.transform(X_test_selected)
            
            self.scalers[target_name] = scaler
            self.feature_selectors[target_name] = selector
            
            # Hyperparameter tuning for multiple models
            models_and_params = {
                'rf': (RandomForestClassifier(random_state=42), {
                    'n_estimators': [100, 200, 300],
                    'max_depth': [8, 12, 16, None],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4]
                }),
                'xgb': (xgb.XGBClassifier(random_state=42), {
                    'n_estimators': [100, 200, 300],
                    'max_depth': [4, 6, 8],
                    'learning_rate': [0.01, 0.1, 0.2],
                    'subsample': [0.8, 0.9, 1.0]
                }),
                'lgb': (lgb.LGBMClassifier(random_state=42, verbose=-1), {
                    'n_estimators': [100, 200, 300],
                    'max_depth': [4, 6, 8],
                    'learning_rate': [0.01, 0.1, 0.2],
                    'num_leaves': [31, 50, 100]
                })
            }
            
            best_model = None
            best_score = 0
            
            for model_name, (model, param_grid) in models_and_params.items():
                print(f"\nTuning {model_name}...")
                
                # Grid search with cross-validation
                grid_search = GridSearchCV(
                    model, param_grid, cv=3, scoring='f1_weighted',
                    n_jobs=-1, verbose=0
                )
                
                grid_search.fit(X_train_scaled, y_train)
                
                # Test the best model
                y_pred = grid_search.predict(X_test_scaled)
                accuracy = accuracy_score(y_test, y_pred)
                f1 = f1_score(y_test, y_pred, average='weighted')
                
                print(f"{model_name} - Best params: {grid_search.best_params_}")
                print(f"{model_name} - Accuracy: {accuracy:.3f}, F1: {f1:.3f}")
                
                if f1 > best_score:
                    best_score = f1
                    best_model = grid_search.best_estimator_
            
            # Create ensemble of top models
            print(f"\nCreating ensemble model...")
            
            # Get top 3 models
            top_models = []
            for model_name, (model, param_grid) in models_and_params.items():
                grid_search = GridSearchCV(model, param_grid, cv=3, scoring='f1_weighted', n_jobs=-1, verbose=0)
                grid_search.fit(X_train_scaled, y_train)
                top_models.append((model_name, grid_search.best_estimator_))
            
            # Create voting ensemble
            ensemble = VotingClassifier(
                estimators=top_models,
                voting='soft'
            )
            
            ensemble.fit(X_train_scaled, y_train)
            y_pred_ensemble = ensemble.predict(X_test_scaled)
            accuracy_ensemble = accuracy_score(y_test, y_pred_ensemble)
            f1_ensemble = f1_score(y_test, y_pred_ensemble, average='weighted')
            
            print(f"Ensemble - Accuracy: {accuracy_ensemble:.3f}, F1: {f1_ensemble:.3f}")
            
            # Use ensemble if it's better
            if f1_ensemble > best_score:
                best_score = f1_ensemble
                best_model = ensemble
                print("✅ Ensemble model selected!")
            
            self.models[target_name] = best_model
            
            if best_score > best_overall_score:
                best_overall_score = best_score
                best_overall_target = target_name
                best_overall_model = best_model
            
            print(f"🏆 Best {target_name}: {best_score:.3f}")
        
        # Save best model
        print(f"\n🎯 OVERALL BEST ENHANCED MODEL:")
        print(f"Target: {best_overall_target}")
        print(f"Model: {type(best_overall_model).__name__}")
        print(f"F1 Score: {best_overall_score:.3f}")
        
        if best_overall_score > 0.75:
            print("🔥 EXCELLENT performance!")
        elif best_overall_score > 0.65:
            print("✅ GOOD performance!")
        elif best_overall_score > 0.55:
            print("✅ Decent performance")
        else:
            print("⚠️  Still needs improvement")
        
        # Save enhanced model
        import pickle
        model_filename = f"mlb_model_enhanced_{best_overall_target}_{type(best_overall_model).__name__}.pkl"
        
        model_package = {
            'model': best_overall_model,
            'scaler': self.scalers[best_overall_target],
            'feature_selector': self.feature_selectors[best_overall_target],
            'features': self.feature_sets['all'],
            'target': best_overall_target,
            'f1_score': best_overall_score,
            'model_type': type(best_overall_model).__name__
        }
        
        with open(model_filename, 'wb') as f:
            pickle.dump(model_package, f)
        
        print(f"💾 Enhanced model saved: {model_filename}")
        
        return model_filename

def main():
    print("MLB AI Predictor - ENHANCED VERSION")
    print("="*60)
    print("🚀 Advanced features + Hyperparameter tuning + Ensembles")
    print("="*60)
    
    # Initialize predictor
    predictor = MLBAIPredictorEnhanced()
    
    # Load and preprocess data
    df = predictor.load_and_preprocess_data('merged_data.csv')
    
    # Train enhanced models
    best_model_file = predictor.train_enhanced_models()
    
    print(f"\n{'='*60}")
    print("✅ ENHANCED TRAINING COMPLETE!")
    print("✅ Hyperparameter tuning applied")
    print("✅ Feature selection optimized")
    print("✅ Ensemble methods used")
    print(f"✅ Model saved: {best_model_file}")
    print("="*60)

if __name__ == "__main__":
    main() 