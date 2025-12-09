"""
MODULE DE NETTOYAGE - VENTE UNIQUEMENT
======================================

MODIFICATIONS:
1.  Filtre UNIQUEMENT transaction_type = 'acheter'
2.  Supprime toutes les locations
3.  Optimisé pour les prix de vente (20k - 10M TND)

"""

import pandas as pd
import numpy as np
from pymongo import MongoClient
import json
import logging
from datetime import datetime
from typing import Dict, Tuple

# Configuration du logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('data_cleaning_vente.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class BigDatisDataCleanerVenteOnly:    
    def __init__(self, mongo_config: Dict):
        self.mongo_config = mongo_config
        self.mongo_client = None
        self.collection = None
        self.df_raw = None
        self.df_cleaned = None
        
        # Statistiques
        self.stats = {
            'initial_count': 0,
            'after_transaction_filter': 0,
            'after_outliers': 0,
            'final_count': 0,
            'removed_total': 0,
            'removed_percentage': 0
        }
    
    def connect_mongodb(self) -> bool:
        try:
            mongo_uri = f"mongodb://{self.mongo_config['username']}:{self.mongo_config['password']}@{self.mongo_config['host']}:{self.mongo_config['port']}/?authSource=admin"
            
            logger.info(f"[MONGO] Connexion à {self.mongo_config['host']}:{self.mongo_config['port']}...")
            
            self.mongo_client = MongoClient(mongo_uri, serverSelectionTimeoutMS=10000)
            self.mongo_client.admin.command('ping')
            
            db = self.mongo_client[self.mongo_config['db_name']]
            self.collection = db[self.mongo_config['collection_name']]
            
            total_docs = self.collection.count_documents({})
            logger.info(f"[✓] MongoDB connecté - {total_docs:,} documents")
            
            return True
            
        except Exception as e:
            logger.error(f"[✗] Erreur connexion MongoDB: {e}")
            return False
    
    def load_raw_data(self) -> pd.DataFrame:
        logger.info(" CHARGEMENT DES DONNÉES - VENTE UNIQUEMENT")
        
        # 🆕 FILTRE CRITIQUE: UNIQUEMENT LES VENTES
        query = {
            'price': {'$ne': None, '$gt': 0},
            'surface': {'$ne': None, '$gt': 0},
            'governorate': {'$ne': None},
            'property_type': {'$ne': None},
            'transaction_type': 'acheter'  
        }
        
        logger.info("\n Filtres MongoDB:")
        logger.info("   price != null AND price > 0")
        logger.info("   surface != null AND surface > 0")
        logger.info("   governorate != null")
        logger.info("   property_type != null")
        logger.info("   transaction_type = 'acheter' (VENTE UNIQUEMENT)")
        
        # Chargement
        cursor = self.collection.find(query)
        data = list(cursor)
        self.df_raw = pd.DataFrame(data)
        
        self.stats['initial_count'] = len(self.df_raw)
        self.stats['after_transaction_filter'] = len(self.df_raw)
        
        logger.info(f"\n {len(self.df_raw):,} propriétés EN VENTE chargées")
        
        # Vérification: s'assurer qu'il n'y a QUE des ventes
        if 'transaction_type' in self.df_raw.columns:
            unique_types = self.df_raw['transaction_type'].unique()
            logger.info(f"\n Vérification types de transaction: {unique_types}")
            
            if len(unique_types) > 1 or (len(unique_types) == 1 and unique_types[0] != 'acheter'):
                logger.warning(f"  ATTENTION: Types non-vente détectés!")
                # Filtrer à nouveau pour être sûr
                self.df_raw = self.df_raw[self.df_raw['transaction_type'] == 'acheter']
                logger.info(f"   Après filtrage: {len(self.df_raw):,} propriétés")
        
        # Sélection des colonnes pertinentes
        columns = [
            'price',
            'governorate',
            'delegation',
            'district',
            'property_type',
            'transaction_type',  # On garde pour validation
            'surface',
            'bedrooms',
            'rooms',
            'bathrooms'
        ]
        
        # Garder uniquement les colonnes existantes
        available_cols = [col for col in columns if col in self.df_raw.columns]
        self.df_raw = self.df_raw[available_cols]
        
        logger.info(f"\n Colonnes sélectionnées: {', '.join(available_cols)}")
        
        return self.df_raw
    
    def remove_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("\n" + "="*60)
        logger.info(" SUPPRESSION DES OUTLIERS - VENTE")
        logger.info("="*60)
        
        initial_count = len(df)
        
        # 1. Filtrage des prix outliers (VENTE uniquement)
        logger.info("\n Filtrage des prix outliers...")
        logger.info("   Seuils pour VENTE: 20,000 - 10,000,000 TND")
        
        df_filtered = df[
            (df['price'] >= 20000) & 
            (df['price'] <= 10000000)
        ]
        
        removed_price = initial_count - len(df_filtered)
        logger.info(f"   • Avant: {initial_count:,} propriétés")
        logger.info(f"   • Après: {len(df_filtered):,} propriétés")
        logger.info(f"   • Supprimées: {removed_price:,} ({removed_price/initial_count*100:.1f}%)")
        
        # Statistiques des prix
        logger.info(f"\n Distribution des prix (après filtrage):")
        logger.info(f"   • Min:     {df_filtered['price'].min():>12,.0f} TND")
        logger.info(f"   • Q1 (25%): {df_filtered['price'].quantile(0.25):>12,.0f} TND")
        logger.info(f"   • Médiane: {df_filtered['price'].median():>12,.0f} TND")
        logger.info(f"   • Q3 (75%): {df_filtered['price'].quantile(0.75):>12,.0f} TND")
        logger.info(f"   • Max:     {df_filtered['price'].max():>12,.0f} TND")
        logger.info(f"   • Moyenne: {df_filtered['price'].mean():>12,.0f} TND")
        
        df = df_filtered
        
        # 2. Filtrage des surfaces outliers
        logger.info("\n Filtrage des surfaces outliers...")
        logger.info("   Seuils: 10 - 5,000 m²")
        
        before_surface = len(df)
        df = df[(df['surface'] >= 10) & (df['surface'] <= 5000)]
        removed_surface = before_surface - len(df)
        
        logger.info(f"   • Avant: {before_surface:,} propriétés")
        logger.info(f"   • Après: {len(df):,} propriétés")
        logger.info(f"   • Supprimées: {removed_surface:,} ({removed_surface/before_surface*100:.1f}%)")
        
        # Statistiques finales
        total_removed = initial_count - len(df)
        logger.info(f"\n Résumé outliers:")
        logger.info(f"   • Total initial:   {initial_count:,}")
        logger.info(f"   • Total final:     {len(df):,}")
        logger.info(f"   • Total supprimé:  {total_removed:,} ({total_removed/initial_count*100:.1f}%)")
        
        self.stats['after_outliers'] = len(df)
        
        return df
    
    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("\n" + "="*60)
        logger.info(" GESTION DES VALEURS MANQUANTES")
        logger.info("="*60)
        
        # Afficher les valeurs manquantes avant
        logger.info(f"\n Valeurs manquantes AVANT:")
        missing_before = df.isnull().sum()
        for col, count in missing_before.items():
            if count > 0:
                logger.info(f"   • {col}: {count:,} ({count/len(df)*100:.1f}%)")
        
        if missing_before.sum() == 0:
            logger.info("    Aucune valeur manquante!")
        
        # 1. Bedrooms: remplir avec médiane par type de propriété
        if 'bedrooms' in df.columns:
            for prop_type in df['property_type'].unique():
                mask = df['property_type'] == prop_type
                median_bedrooms = df.loc[mask, 'bedrooms'].median()
                
                if pd.notna(median_bedrooms):
                    df.loc[mask & df['bedrooms'].isnull(), 'bedrooms'] = median_bedrooms
            
            logger.info(f"\n Bedrooms: rempli avec médiane par type")
        
        # 2. Delegation: remplacer par "Unknown"
        if 'delegation' in df.columns:
            df['delegation'].fillna('Unknown', inplace=True)
            logger.info(f" Delegation: rempli avec 'Unknown'")
        
        # 3. District: remplacer par "Unknown"
        if 'district' in df.columns:
            df['district'].fillna('Unknown', inplace=True)
            logger.info(f" District: rempli avec 'Unknown'")
        
        # 4. Rooms: remplacer par bedrooms + 1
        if 'rooms' in df.columns and 'bedrooms' in df.columns:
            df['rooms'].fillna(df['bedrooms'] + 1, inplace=True)
            logger.info(f" Rooms: rempli avec bedrooms + 1")
        
        # 5. Bathrooms: remplacer par 1
        if 'bathrooms' in df.columns:
            df['bathrooms'].fillna(1, inplace=True)
            logger.info(f" Bathrooms: rempli avec 1")
        
        # Afficher les valeurs manquantes après
        logger.info(f"\n Valeurs manquantes APRÈS:")
        missing_after = df.isnull().sum()
        if missing_after.sum() > 0:
            for col, count in missing_after.items():
                if count > 0:
                    logger.info(f"   • {col}: {count:,}")
        else:
            logger.info("    Aucune valeur manquante!")
        
        return df
    
    def feature_engineering(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("\n" + "="*60)
        logger.info("  FEATURE ENGINEERING - VENTE")
        logger.info("="*60)
        
        # 1. Prix au m²
        df['price_per_m2'] = df['price'] / df['surface']
        logger.info(" Créé: price_per_m2 (prix / surface)")
        
        # 2. Ratio chambres/surface
        if 'bedrooms' in df.columns:
            df['bedrooms_ratio'] = df['bedrooms'] / (df['surface'] / 100)
            logger.info(" Créé: bedrooms_ratio (chambres par 100m²)")
        
        # 3. Bien de luxe
        df['is_luxury'] = (df['property_type'] == 'Maison et villa de luxe').astype(int)
        logger.info(" Créé: is_luxury (1 si villa de luxe, 0 sinon)")
        
        # 4. Tier de location (zone premium)
        premium_governorates = ['Tunis', 'Ariana', 'La Marsa', 'Carthage']
        df['location_tier'] = df['governorate'].apply(
            lambda x: 1 if x in premium_governorates else 2
        )
        logger.info(" Créé: location_tier (1=premium, 2=standard)")
        
        # 5. Catégorie de surface
        def surface_category(surface):
            if surface < 80:
                return 'petit'
            elif surface < 150:
                return 'moyen'
            else:
                return 'grand'
        
        df['surface_category'] = df['surface'].apply(surface_category)
        logger.info(" Créé: surface_category (petit/moyen/grand)")
        
        logger.info(f"\n Total nouvelles features: 5")
        logger.info(f" Total colonnes maintenant: {df.shape[1]}")
        
        # Statistiques par type de propriété
        logger.info(f"\n Distribution par type de propriété:")
        prop_counts = df['property_type'].value_counts()
        for prop_type, count in prop_counts.items():
            pct = count / len(df) * 100
            avg_price = df[df['property_type'] == prop_type]['price'].mean()
            logger.info(f"   • {prop_type:30s}: {count:>6,} ({pct:>5.1f}%)  Prix moyen: {avg_price:>12,.0f} TND")
        
        return df
    
    def clean_data(self) -> pd.DataFrame:
        logger.info("\n" + "="*80)
        logger.info(" DÉMARRAGE DU NETTOYAGE - VENTE UNIQUEMENT")
        logger.info("="*80)
        
        # 1. Charger les données brutes (VENTE uniquement)
        df = self.load_raw_data()
        
        # 2. Supprimer les outliers
        df = self.remove_outliers(df)
        
        # 3. Gérer les valeurs manquantes
        df = self.handle_missing_values(df)
        
        # 4. Feature engineering
        df = self.feature_engineering(df)
        
        # Statistiques finales
        self.stats['final_count'] = len(df)
        self.stats['removed_total'] = self.stats['initial_count'] - self.stats['final_count']
        self.stats['removed_percentage'] = (
            self.stats['removed_total'] / self.stats['initial_count'] * 100
        ) if self.stats['initial_count'] > 0 else 0
        
        self.df_cleaned = df
        
        logger.info("\n" + "="*80)
        logger.info(" RÉSUMÉ DU NETTOYAGE - VENTE")
        logger.info("="*80)
        logger.info(f"   • Données initiales (MongoDB):    {self.stats['initial_count']:>8,}")
        logger.info(f"   • Après filtre vente uniquement:  {self.stats['after_transaction_filter']:>8,}")
        logger.info(f"   • Après suppression outliers:     {self.stats['after_outliers']:>8,}")
        logger.info(f"   • Données finales:                {self.stats['final_count']:>8,}")
        logger.info(f"   • Total supprimé:                 {self.stats['removed_total']:>8,} ({self.stats['removed_percentage']:.1f}%)")
        logger.info("="*80)
        
        return df
    
    def save_to_json(self, output_path: str = 'cleaned_data_vente.json') -> bool:
        logger.info("\n" + "="*60)
        logger.info(" SAUVEGARDE DES DONNÉES - VENTE")
        logger.info("="*60)
        
        if self.df_cleaned is None:
            logger.error("[✗] Aucune donnée à sauvegarder. Exécutez clean_data() d'abord.")
            return False
        
        try:
            logger.info(f"\n Sauvegarde dans: {output_path}")
            
            # Convertir en dictionnaire
            data_dict = {
                'metadata': {
                    'created_at': datetime.now().isoformat(),
                    'transaction_type': 'vente_only',  # 🆕 Indication claire
                    'total_properties': len(self.df_cleaned),
                    'source': 'MongoDB - Bigdatis_Scraper (VENTE uniquement)',
                    'cleaning_stats': self.stats,
                    'columns': list(self.df_cleaned.columns)
                },
                'data': self.df_cleaned.to_dict(orient='records')
            }
            
            # Sauvegarder en JSON
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(data_dict, f, ensure_ascii=False, indent=2)
            
            # Taille du fichier
            import os
            file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
            
            logger.info(f" Fichier sauvegardé!")
            logger.info(f"   • Taille:      {file_size_mb:.2f} MB")
            logger.info(f"   • Propriétés:  {len(self.df_cleaned):,}")
            logger.info(f"   • Colonnes:    {len(self.df_cleaned.columns)}")
            logger.info(f"   • Type:        VENTE UNIQUEMENT")
            
            return True
            
        except Exception as e:
            logger.error(f"[✗] Erreur lors de la sauvegarde: {e}")
            return False
    
    def close(self):
        """Ferme la connexion MongoDB"""
        if self.mongo_client:
            self.mongo_client.close()
            logger.info("\n[✓] Connexion MongoDB fermée")


def main():
    print("="*80)
    print(" MODULE DE NETTOYAGE DES DONNÉES BIGDATIS - VENTE UNIQUEMENT")
    print("="*80)
    print()
    
    # Configuration MongoDB
    mongo_config = {
        'host': '185.97.144.101',
        'port': 26710,
        'username': 'mongo',
        'password': 'jbwpnzrz64hwybdo',
        'db_name': 'Yassine_Test',
        'collection_name': 'Bigdatis_Scraper'
    }
    
    # Créer le cleaner
    cleaner = BigDatisDataCleanerVenteOnly(mongo_config)
    
    try:
        # 1. Connexion MongoDB
        if not cleaner.connect_mongodb():
            print("\n Impossible de se connecter à MongoDB")
            return
        
        # 2. Nettoyer les données (VENTE uniquement)
        df_cleaned = cleaner.clean_data()
        
        # 3. Sauvegarder en JSON
        success = cleaner.save_to_json('cleaned_data_vente.json')
        
        if success:
            print("\n" + "="*80)
            print(" NETTOYAGE TERMINÉ AVEC SUCCÈS!")
            print("="*80)
            print(f"\n Fichier créé: cleaned_data_vente.json")
            print(f" Propriétés EN VENTE nettoyées: {len(df_cleaned):,}")
            print(f" Colonnes: {len(df_cleaned.columns)}")
            print(f" Prix moyen: {df_cleaned['price'].mean():,.0f} TND")
            print(f" Surface moyenne: {df_cleaned['surface'].mean():.0f} m²")
            print()
            print(" Vous pouvez maintenant:")
            print("   1. Entraîner le modèle avec cleaned_data_vente.json")
            print("   2. Créer un modèle SÉPARÉ pour les locations si besoin")
            print()
        else:
            print("\n Erreur lors de la sauvegarde")
        
    except Exception as e:
        logger.error(f"\n Erreur: {e}")
        import traceback
        logger.error(traceback.format_exc())
    
    finally:
        cleaner.close()


if __name__ == "__main__":
    main()