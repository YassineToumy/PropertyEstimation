"""
Backend Flask - API d'Estimation de Prix Immobilier
====================================================

Endpoints:
- GET  /                    → Page d'accueil (HTML)
- GET  /api/stats           → Statistiques du modèle
- GET  /api/charts          → Données pour les graphiques
- GET  /api/locations       → Liste des gouvernorats/délégations/districts
- POST /api/predict         → Prédiction de prix
- POST /api/feedback        → Feedback utilisateur (pour stats)

"""

from flask import Flask, render_template, jsonify, request
from flask_cors import CORS
import joblib
import pandas as pd
import numpy as np
import json
import os
from datetime import datetime

app = Flask(__name__)
CORS(app)

# ==========================================
# CONFIGURATION
# ==========================================

MODEL_PATH = 'models/random_forest_model.pkl'
ENCODERS_PATH = 'models/label_encoders.pkl'
FEATURES_PATH = 'models/feature_columns.pkl'
METRICS_PATH = 'metrics/training_metrics.json'
CLEANED_DATA_PATH = 'cleaned_data.json'

# Variables globales
model = None
encoders = None
feature_columns = None
metrics = None
df_data = None

# ==========================================
# CHARGEMENT DU MODÈLE
# ==========================================

def load_model():
    """Charge le modèle et les artifacts"""
    global model, encoders, feature_columns, metrics, df_data
    
    try:
        print("🔄 Chargement du modèle...")
        
        # Charger le modèle
        if os.path.exists(MODEL_PATH):
            model = joblib.load(MODEL_PATH)
            print(f"✅ Modèle chargé: {MODEL_PATH}")
        else:
            print(f"❌ Modèle introuvable: {MODEL_PATH}")
            return False
        
        # Charger les encoders
        if os.path.exists(ENCODERS_PATH):
            encoders = joblib.load(ENCODERS_PATH)
            print(f"✅ Encoders chargés: {ENCODERS_PATH}")
        else:
            print(f"❌ Encoders introuvables: {ENCODERS_PATH}")
            return False
        
        # Charger les feature columns
        if os.path.exists(FEATURES_PATH):
            feature_columns = joblib.load(FEATURES_PATH)
            print(f"✅ Features chargées: {FEATURES_PATH}")
        else:
            print(f"❌ Features introuvables: {FEATURES_PATH}")
            return False
        
        # Charger les métriques
        if os.path.exists(METRICS_PATH):
            with open(METRICS_PATH, 'r', encoding='utf-8') as f:
                metrics = json.load(f)
            print(f"✅ Métriques chargées: {METRICS_PATH}")
        else:
            print(f"⚠️ Métriques introuvables: {METRICS_PATH}")
            metrics = {}
        
        # Charger les données nettoyées pour les listes de choix
        if os.path.exists(CLEANED_DATA_PATH):
            with open(CLEANED_DATA_PATH, 'r', encoding='utf-8') as f:
                data_json = json.load(f)
            df_data = pd.DataFrame(data_json['data'])
            print(f"✅ Données chargées: {CLEANED_DATA_PATH}")
        else:
            print(f"⚠️ Données introuvables: {CLEANED_DATA_PATH}")
            df_data = None
        
        print("✅ Tous les fichiers chargés avec succès!")
        return True
        
    except Exception as e:
        print(f"❌ Erreur lors du chargement: {e}")
        return False


# ==========================================
# ROUTES - PAGE HTML
# ==========================================

@app.route('/')
def index():
    """Page d'accueil"""
    return render_template('/index.html')


# ==========================================
# API - STATISTIQUES
# ==========================================

@app.route('/api/stats')
def get_stats():
    """Retourne les statistiques du modèle"""
    
    if metrics is None:
        return jsonify({'error': 'Métriques non disponibles'}), 500
    
    stats = {
        'model_info': {
            'type': metrics.get('model', 'RandomForestRegressor'),
            'training_date': metrics.get('training_date', 'N/A'),
            'data_source': metrics.get('data_source', 'cleaned_data.json')
        },
        'dataset': {
            'total': metrics.get('dataset_size', {}).get('total', 0),
            'train': metrics.get('dataset_size', {}).get('train', 0),
            'test': metrics.get('dataset_size', {}).get('test', 0),
            'features': metrics.get('n_features', 0)
        },
        'performance': {
            'r2_score': metrics.get('test_metrics', {}).get('r2', 0),
            'mae': metrics.get('test_metrics', {}).get('mae', 0),
            'rmse': metrics.get('test_metrics', {}).get('rmse', 0),
            'mape': metrics.get('test_metrics', {}).get('mape', 0)
        },
        'cross_validation': {
            'r2_mean': metrics.get('cross_validation', {}).get('cv_r2_mean', 0),
            'r2_std': metrics.get('cross_validation', {}).get('cv_r2_std', 0)
        }
    }
    
    return jsonify(stats)


# ==========================================
# API - DONNÉES POUR GRAPHIQUES
# ==========================================

@app.route('/api/charts')
def get_charts():
    """Retourne les données pour les graphiques"""
    
    if df_data is None:
        return jsonify({'error': 'Données non disponibles'}), 500
    
    try:
        # Graphique 1: Distribution par gouvernorat
        gov_counts = df_data['governorate'].value_counts().head(10).to_dict()
        
        # Graphique 2: Distribution par type de propriété
        type_counts = df_data['property_type'].value_counts().to_dict()
        
        # Graphique 3: Prix moyen par gouvernorat
        avg_price_gov = df_data.groupby('governorate')['price'].mean().sort_values(ascending=False).head(10).to_dict()
        
        # Graphique 4: Distribution des prix (histogram)
        price_hist, price_bins = np.histogram(df_data['price'], bins=30)
        
        # Graphique 5: Distribution des surfaces
        surface_hist, surface_bins = np.histogram(df_data['surface'], bins=30)
        
        charts_data = {
            'governorate_distribution': {
                'labels': list(gov_counts.keys()),
                'values': list(gov_counts.values())
            },
            'property_type_distribution': {
                'labels': list(type_counts.keys()),
                'values': list(type_counts.values())
            },
            'avg_price_by_governorate': {
                'labels': list(avg_price_gov.keys()),
                'values': [int(v) for v in avg_price_gov.values()]
            },
            'price_distribution': {
                'bins': [int(b) for b in price_bins[:-1]],
                'values': [int(v) for v in price_hist]
            },
            'surface_distribution': {
                'bins': [int(b) for b in surface_bins[:-1]],
                'values': [int(v) for v in surface_hist]
            }
        }
        
        return jsonify(charts_data)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ==========================================
# API - LISTES DE CHOIX
# ==========================================

@app.route('/api/locations')
def get_locations():
    """Retourne les listes de gouvernorats, délégations, districts"""
    
    if df_data is None:
        return jsonify({'error': 'Données non disponibles'}), 500
    
    try:
        # Liste unique de gouvernorats
        governorates = sorted(df_data['governorate'].unique().tolist())
        
        # Délégations par gouvernorat
        delegations_by_gov = {}
        for gov in governorates:
            delegations = df_data[df_data['governorate'] == gov]['delegation'].unique().tolist()
            delegations = [d for d in delegations if d and d != 'Unknown']
            delegations_by_gov[gov] = sorted(delegations) if delegations else []
        
        # Districts par délégation (pour les gouvernorats principaux)
        districts_by_delegation = {}
        for gov in governorates:
            for deleg in delegations_by_gov.get(gov, []):
                mask = (df_data['governorate'] == gov) & (df_data['delegation'] == deleg)
                districts = df_data[mask]['district'].unique().tolist()
                districts = [d for d in districts if d and d != 'Unknown']
                
                key = f"{gov}|{deleg}"
                districts_by_delegation[key] = sorted(districts) if districts else []
        
        # Types de propriété
        property_types = sorted(df_data['property_type'].unique().tolist())
        
        # Types de transaction
        transaction_types = ['acheter', 'louer']
        
        locations_data = {
            'governorates': governorates,
            'delegations_by_governorate': delegations_by_gov,
            'districts_by_delegation': districts_by_delegation,
            'property_types': property_types,
            'transaction_types': transaction_types
        }
        
        return jsonify(locations_data)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ==========================================
# API - PRÉDICTION
# ==========================================

@app.route('/api/predict', methods=['POST'])
# ==========================================
# API - PRÉDICTION (MODIFIÉ)
# ==========================================

@app.route('/api/predict', methods=['POST'])
def predict_price():
    """Prédit le prix d'une propriété"""
    
    if model is None or encoders is None:
        return jsonify({'error': 'Modèle non chargé'}), 500
    
    try:
        # Récupérer les données du formulaire
        data = request.get_json()
        
        # Créer un DataFrame avec les données
        property_data = {
            'governorate': data.get('governorate'),
            'delegation': data.get('delegation', 'Unknown'),
            'district': data.get('district', 'Unknown'),
            'property_type': data.get('property_type'),
            'transaction_type': data.get('transaction_type'),
            'surface': float(data.get('surface')),
            'bedrooms': int(data.get('bedrooms', 0)) if data.get('bedrooms') else None,
            'rooms': int(data.get('rooms', 0)) if data.get('rooms') else None,
            'bathrooms': int(data.get('bathrooms', 1)) if data.get('bathrooms') else 1
        }
        
        prop_df = pd.DataFrame([property_data])
        
        # Feature engineering (identique au training)
        prop_df['price_per_m2'] = 0  # Temporaire
        
        if prop_df['bedrooms'].iloc[0] is not None:
            prop_df['bedrooms_ratio'] = prop_df['bedrooms'] / (prop_df['surface'] / 100)
        else:
            prop_df['bedrooms_ratio'] = 0
        
        prop_df['is_luxury'] = (prop_df['property_type'] == 'Maison et villa de luxe').astype(int)
        
        premium_governorates = ['Tunis', 'Ariana', 'La Marsa', 'Carthage']
        prop_df['location_tier'] = prop_df['governorate'].apply(
            lambda x: 1 if x in premium_governorates else 2
        )
        
        def surface_category(surface):
            if surface < 80:
                return 'petit'
            elif surface < 150:
                return 'moyen'
            else:
                return 'grand'
        
        prop_df['surface_category'] = prop_df['surface'].apply(surface_category)
        
        # Remplir rooms si manquant
        if prop_df['rooms'].iloc[0] is None or prop_df['rooms'].iloc[0] == 0:
            if prop_df['bedrooms'].iloc[0] is not None:
                prop_df['rooms'] = prop_df['bedrooms'] + 1
            else:
                prop_df['rooms'] = 3
        
        # Encodage
        for feature, encoder in encoders.items():
            if feature in prop_df.columns:
                try:
                    prop_df[f'{feature}_encoded'] = encoder.transform(prop_df[feature].astype(str))
                except:
                    # Si catégorie inconnue, utiliser la plus fréquente (0)
                    prop_df[f'{feature}_encoded'] = 0
        
        # 🆕 AJOUTER LES FEATURES GÉOGRAPHIQUES
        # ==========================================
        location_stats = joblib.load('models/location_stats.pkl')
        
        gov = prop_df['governorate'].iloc[0]
        deleg = prop_df['delegation'].iloc[0]
        dist = prop_df['district'].iloc[0]
        
        # Appliquer les features géographiques
        prop_df['governorate_mean_price'] = location_stats['governorate_mean_price'].get(
            gov, location_stats['global_mean_price']
        )
        prop_df['delegation_mean_price'] = location_stats['delegation_mean_price'].get(
            deleg, location_stats['global_mean_price']
        )
        prop_df['district_mean_price'] = location_stats['district_mean_price'].get(
            dist, location_stats['global_mean_price']
        )
        prop_df['delegation_mean_price_per_m2'] = location_stats['delegation_mean_price_per_m2'].get(
            deleg, 0
        )
        prop_df['delegation_tier'] = location_stats['delegation_tiers'].get(deleg, 3)
        prop_df['governorate_price_ratio'] = location_stats['governorate_price_ratio'].get(gov, 1.0)
        prop_df['delegation_price_ratio'] = location_stats['delegation_price_ratio'].get(deleg, 1.0)
        prop_df['delegation_luxury_density'] = location_stats['delegation_luxury_density'].get(deleg, 0.0)
        
        # Sélectionner les features dans le bon ordre
        X_pred = prop_df[feature_columns]
        
        # Remplir les valeurs manquantes si nécessaire
        X_pred = X_pred.fillna(0)
        
        # Prédiction
        predicted_price = model.predict(X_pred)[0]
        
        # Calculer la marge d'erreur (basée sur MAE)
        mae = metrics.get('test_metrics', {}).get('mae', 35000)
        confidence_min = max(0, predicted_price - mae)
        confidence_max = predicted_price + mae
        
        result = {
            'success': True,
            'predicted_price': int(predicted_price),
            'confidence_interval': {
                'min': int(confidence_min),
                'max': int(confidence_max)
            },
            'mae': int(mae),
            'property_summary': {
                'governorate': property_data['governorate'],
                'delegation': property_data['delegation'],
                'type': property_data['property_type'],
                'surface': property_data['surface'],
                'transaction': property_data['transaction_type']
            }
        }
        
        return jsonify(result)
        
    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        print(f"❌ ERREUR PRÉDICTION: {error_details}")
        return jsonify({'error': str(e), 'success': False, 'details': error_details}), 500
# ==========================================
# API - FEEDBACK UTILISATEUR
# ==========================================

@app.route('/api/feedback', methods=['POST'])
def submit_feedback():
    """Enregistre le feedback utilisateur (pour l'instant statique)"""
    
    try:
        data = request.get_json()
        
        feedback = {
            'timestamp': datetime.now().isoformat(),
            'predicted_price': data.get('predicted_price'),
            'feedback_type': data.get('feedback_type'),  # 'good' ou 'bad'
            'property_data': data.get('property_data')
        }
        
        # Pour l'instant, juste logger (pas de sauvegarde)
        print(f"📊 Feedback reçu: {feedback['feedback_type']} pour prix {feedback['predicted_price']}")
        
        return jsonify({
            'success': True,
            'message': 'Merci pour votre retour!'
        })
        
    except Exception as e:
        return jsonify({'error': str(e), 'success': False}), 500


# ==========================================
# LANCEMENT DE L'APPLICATION
# ==========================================

if __name__ == '__main__':
    print("="*60)
    print("🚀 DÉMARRAGE DU SERVEUR FLASK")
    print("="*60)
    
    # Charger le modèle au démarrage
    if load_model():
        print("\n✅ Serveur prêt!")
        print("📍 URL: http://localhost:5000")
        print("="*60)
        
        app.run(host='0.0.0.0', port=5000, debug=True)
    else:
        print("\n❌ Impossible de démarrer le serveur")
        print("Vérifiez que les fichiers suivants existent:")
        print(f"  - {MODEL_PATH}")
        print(f"  - {ENCODERS_PATH}")
        print(f"  - {FEATURES_PATH}")