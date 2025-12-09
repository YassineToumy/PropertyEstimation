"""
Feature Engineering Géographique Avancé
========================================

PROBLÈME: Label Encoding (Tunis=0, Ariana=1) ne capture pas la VALEUR des zones

SOLUTIONS:
1. Prix moyen par zone (Target Encoding)
2. Catégorisation par standing (Luxe, Premium, Standard, Populaire)
3. Prix au m² par zone
4. Densité de propriétés chères

"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder


class GeographicFeatureEngineer:
    """
    Crée des features géographiques qui capturent la VALEUR des zones
    """
    
    def __init__(self, df: pd.DataFrame):
        """
        Args:
            df: DataFrame avec colonnes: price, governorate, delegation, district, surface
        """
        self.df = df
        self.location_stats = {}
        
    # ==========================================
    # MÉTHODE 1: PRIX MOYEN PAR ZONE (Target Encoding)
    # ==========================================
    
    def create_mean_price_features(self):
        """
        Crée des features basées sur le PRIX MOYEN de chaque zone
        
        Returns:
            DataFrame avec nouvelles colonnes:
            - governorate_mean_price
            - delegation_mean_price  
            - district_mean_price
            - delegation_mean_price_per_m2
        """
        print("\n" + "="*60)
        print("MÉTHODE 1: PRIX MOYEN PAR ZONE")
        print("="*60)
        
        df = self.df.copy()
        
        # 1. Prix moyen par gouvernorat
        gov_mean_price = df.groupby('governorate')['price'].mean()
        df['governorate_mean_price'] = df['governorate'].map(gov_mean_price)
        
        print(f"\n Prix moyen par GOUVERNORAT:")
        print(gov_mean_price.sort_values(ascending=False).head(10))
        
        # 2. Prix moyen par délégation
        deleg_mean_price = df.groupby('delegation')['price'].mean()
        df['delegation_mean_price'] = df['delegation'].map(deleg_mean_price)
        
        print(f"\n Prix moyen par DÉLÉGATION (Top 10):")
        print(deleg_mean_price.sort_values(ascending=False).head(10))
        
        # 3. Prix moyen par district
        district_mean_price = df.groupby('district')['price'].mean()
        df['district_mean_price'] = df['district'].map(district_mean_price)
        
        # Remplir les NaN avec la moyenne globale
        global_mean = df['price'].mean()
        df['governorate_mean_price'].fillna(global_mean, inplace=True)
        df['delegation_mean_price'].fillna(global_mean, inplace=True)
        df['district_mean_price'].fillna(global_mean, inplace=True)
        
        # 4. Prix au m² moyen par délégation
        df['price_per_m2_current'] = df['price'] / df['surface']
        deleg_mean_price_m2 = df.groupby('delegation')['price_per_m2_current'].mean()
        df['delegation_mean_price_per_m2'] = df['delegation'].map(deleg_mean_price_m2)
        df['delegation_mean_price_per_m2'].fillna(df['price_per_m2_current'].mean(), inplace=True)
        
        print(f"\n Features créées:")
        print(f"  - governorate_mean_price")
        print(f"  - delegation_mean_price")
        print(f"  - district_mean_price")
        print(f"  - delegation_mean_price_per_m2")
        
        # Sauvegarder les stats
        self.location_stats['governorate_mean_price'] = gov_mean_price.to_dict()
        self.location_stats['delegation_mean_price'] = deleg_mean_price.to_dict()
        self.location_stats['district_mean_price'] = district_mean_price.to_dict()
        self.location_stats['delegation_mean_price_per_m2'] = deleg_mean_price_m2.to_dict()
        
        return df
    
    # ==========================================
    # MÉTHODE 2: CATÉGORISATION PAR STANDING
    # ==========================================
    
    def create_location_tier_features(self):
        """
        Catégorise les zones en TIERS selon leur valeur
        
        Tiers:
        - Tier 1 (Luxe): Prix moyen > 80e percentile
        - Tier 2 (Premium): Prix moyen 60-80e percentile
        - Tier 3 (Standard): Prix moyen 40-60e percentile
        - Tier 4 (Populaire): Prix moyen < 40e percentile
        
        Returns:
            DataFrame avec nouvelles colonnes:
            - delegation_tier (1-4)
            - district_tier (1-4)
        """
        print("MÉTHODE 2: CATÉGORISATION PAR STANDING")
        
        df = self.df.copy()
        
        # Calculer prix moyen par délégation
        deleg_mean_price = df.groupby('delegation')['price'].mean()
        
        # Définir les percentiles
        p80 = deleg_mean_price.quantile(0.80)
        p60 = deleg_mean_price.quantile(0.60)
        p40 = deleg_mean_price.quantile(0.40)
        
        print(f"\n Seuils de prix (délégation):")
        print(f"  Tier 1 (Luxe):      > {p80:,.0f} TND")
        print(f"  Tier 2 (Premium):   {p60:,.0f} - {p80:,.0f} TND")
        print(f"  Tier 3 (Standard):  {p40:,.0f} - {p60:,.0f} TND")
        print(f"  Tier 4 (Populaire): < {p40:,.0f} TND")
        
        # Créer une fonction de mapping
        def assign_tier(mean_price):
            if pd.isna(mean_price):
                return 3  # Standard par défaut
            elif mean_price > p80:
                return 1  # Luxe
            elif mean_price > p60:
                return 2  # Premium
            elif mean_price > p40:
                return 3  # Standard
            else:
                return 4  # Populaire
        
        # Mapper pour chaque délégation
        delegation_tiers = deleg_mean_price.apply(assign_tier)
        df['delegation_tier'] = df['delegation'].map(delegation_tiers)
        df['delegation_tier'].fillna(3, inplace=True)
        
        # Pareil pour district
        district_mean_price = df.groupby('district')['price'].mean()
        district_tiers = district_mean_price.apply(assign_tier)
        df['district_tier'] = df['district'].map(district_tiers)
        df['district_tier'].fillna(3, inplace=True)
        
        # Afficher exemples de chaque tier
        print(f"\n Exemples DÉLÉGATIONS par Tier:")
        for tier in [1, 2, 3, 4]:
            tier_delegations = delegation_tiers[delegation_tiers == tier].index.tolist()[:5]
            tier_name = {1: "Luxe", 2: "Premium", 3: "Standard", 4: "Populaire"}[tier]
            print(f"  Tier {tier} ({tier_name}): {', '.join(tier_delegations)}")
        
        print(f"\n Features créées:")
        print(f"  - delegation_tier (1=Luxe, 4=Populaire)")
        print(f"  - district_tier (1=Luxe, 4=Populaire)")
        
        # Sauvegarder
        self.location_stats['delegation_tiers'] = delegation_tiers.to_dict()
        self.location_stats['district_tiers'] = district_tiers.to_dict()
        
        return df
    
    # ==========================================
    # MÉTHODE 3: RATIO PAR RAPPORT À LA MOYENNE
    # ==========================================
    
    def create_price_ratio_features(self):
        """
        Crée des ratios: Prix zone / Prix global
        
        Exemple:
        - Lac1: 350k TND / 250k TND (moyenne) = 1.4 (40% plus cher)
        - Cité: 120k TND / 250k TND = 0.48 (52% moins cher)
        
        Returns:
            DataFrame avec:
            - governorate_price_ratio
            - delegation_price_ratio
        """
        print("MÉTHODE 3: RATIO PAR RAPPORT À LA MOYENNE")
        
        df = self.df.copy()
        
        # Prix moyen global
        global_mean_price = df['price'].mean()
        print(f"\n Prix moyen global: {global_mean_price:,.0f} TND")
        
        # Ratio gouvernorat
        gov_mean_price = df.groupby('governorate')['price'].mean()
        gov_ratio = gov_mean_price / global_mean_price
        df['governorate_price_ratio'] = df['governorate'].map(gov_ratio)
        
        # Ratio délégation
        deleg_mean_price = df.groupby('delegation')['price'].mean()
        deleg_ratio = deleg_mean_price / global_mean_price
        df['delegation_price_ratio'] = df['delegation'].map(deleg_ratio)
        
        # Remplir NaN avec 1.0 (= moyenne)
        df['governorate_price_ratio'].fillna(1.0, inplace=True)
        df['delegation_price_ratio'].fillna(1.0, inplace=True)
        
        print(f"\n Ratio par GOUVERNORAT:")
        print(gov_ratio.sort_values(ascending=False))
        
        print(f"\n Ratio par DÉLÉGATION (Top 10 plus chers):")
        print(deleg_ratio.sort_values(ascending=False).head(10))
        
        print(f"\n Ratio par DÉLÉGATION (Top 10 moins chers):")
        print(deleg_ratio.sort_values(ascending=True).head(10))
        
        print(f"\n Features créées:")
        print(f"  - governorate_price_ratio (1.0 = moyenne)")
        print(f"  - delegation_price_ratio (>1 = plus cher)")
        
        # Sauvegarder
        self.location_stats['global_mean_price'] = global_mean_price
        self.location_stats['governorate_price_ratio'] = gov_ratio.to_dict()
        self.location_stats['delegation_price_ratio'] = deleg_ratio.to_dict()
        
        return df
    
    # ==========================================
    # MÉTHODE 4: DENSITÉ DE PROPRIÉTÉS CHÈRES
    # ==========================================
    
    def create_luxury_density_features(self):
        """
        Calcule le % de propriétés chères dans chaque zone
        
        Exemple:
        - Lac1: 80% des propriétés > 300k TND
        - Cité: 10% des propriétés > 300k TND
        
        Returns:
            DataFrame avec:
            - delegation_luxury_density
        """
        print("\n" + "="*60)
        print("MÉTHODE 4: DENSITÉ DE PROPRIÉTÉS CHÈRES")
        print("="*60)
        
        df = self.df.copy()
        
        # Définir "propriété chère" = > 75e percentile
        luxury_threshold = df['price'].quantile(0.75)
        print(f"\n Seuil 'propriété chère': {luxury_threshold:,.0f} TND")
        
        # Marquer les propriétés chères
        df['is_luxury_price'] = (df['price'] > luxury_threshold).astype(int)
        
        # Calculer densité par délégation
        deleg_luxury_density = df.groupby('delegation')['is_luxury_price'].mean()
        df['delegation_luxury_density'] = df['delegation'].map(deleg_luxury_density)
        df['delegation_luxury_density'].fillna(0, inplace=True)
        
        print(f"\n Délégations avec le plus de propriétés chères:")
        print(deleg_luxury_density.sort_values(ascending=False).head(10))
        
        print(f"\n Feature créée:")
        print(f"  - delegation_luxury_density (0.0 - 1.0)")
        
        # Sauvegarder
        self.location_stats['luxury_threshold'] = luxury_threshold
        self.location_stats['delegation_luxury_density'] = deleg_luxury_density.to_dict()
        
        return df
    
    # ==========================================
    # MÉTHODE COMPLÈTE: TOUTES LES FEATURES
    # ==========================================
    
    def create_all_geographic_features(self):
        """
        Applique TOUTES les méthodes en une fois
        
        Returns:
            DataFrame avec toutes les features géographiques avancées
        """
        print("CRÉATION DE TOUTES LES FEATURES GÉOGRAPHIQUES")
        
        df = self.df.copy()
        
        # Méthode 1: Prix moyen
        gov_mean = df.groupby('governorate')['price'].mean()
        deleg_mean = df.groupby('delegation')['price'].mean()
        district_mean = df.groupby('district')['price'].mean()
        
        df['governorate_mean_price'] = df['governorate'].map(gov_mean)
        df['delegation_mean_price'] = df['delegation'].map(deleg_mean)
        df['district_mean_price'] = df['district'].map(district_mean)
        
        # Prix au m² moyen
        df['temp_price_m2'] = df['price'] / df['surface']
        deleg_mean_m2 = df.groupby('delegation')['temp_price_m2'].mean()
        df['delegation_mean_price_per_m2'] = df['delegation'].map(deleg_mean_m2)
        
        # Méthode 2: Tiers
        p80 = deleg_mean.quantile(0.80)
        p60 = deleg_mean.quantile(0.60)
        p40 = deleg_mean.quantile(0.40)
        
        def assign_tier(mean_price):
            if pd.isna(mean_price):
                return 3
            elif mean_price > p80:
                return 1
            elif mean_price > p60:
                return 2
            elif mean_price > p40:
                return 3
            else:
                return 4
        
        delegation_tiers = deleg_mean.apply(assign_tier)
        df['delegation_tier'] = df['delegation'].map(delegation_tiers)
        
        # Méthode 3: Ratios
        global_mean = df['price'].mean()
        gov_ratio = gov_mean / global_mean
        deleg_ratio = deleg_mean / global_mean
        
        df['governorate_price_ratio'] = df['governorate'].map(gov_ratio)
        df['delegation_price_ratio'] = df['delegation'].map(deleg_ratio)
        
        # Méthode 4: Densité luxe
        luxury_threshold = df['price'].quantile(0.75)
        df['is_luxury_temp'] = (df['price'] > luxury_threshold).astype(int)
        deleg_luxury_density = df.groupby('delegation')['is_luxury_temp'].mean()
        df['delegation_luxury_density'] = df['delegation'].map(deleg_luxury_density)
        
        # Remplir NaN
        global_mean = df['price'].mean()
        df['governorate_mean_price'].fillna(global_mean, inplace=True)
        df['delegation_mean_price'].fillna(global_mean, inplace=True)
        df['district_mean_price'].fillna(global_mean, inplace=True)
        df['delegation_mean_price_per_m2'].fillna(df['temp_price_m2'].mean(), inplace=True)
        df['delegation_tier'].fillna(3, inplace=True)
        df['governorate_price_ratio'].fillna(1.0, inplace=True)
        df['delegation_price_ratio'].fillna(1.0, inplace=True)
        df['delegation_luxury_density'].fillna(0, inplace=True)
        
        # Nettoyer colonnes temporaires
        df.drop(['temp_price_m2', 'is_luxury_temp'], axis=1, inplace=True)
        
        print(f"\n TOTAL FEATURES GÉOGRAPHIQUES CRÉÉES: 8")
        print(f"  1. governorate_mean_price")
        print(f"  2. delegation_mean_price")
        print(f"  3. district_mean_price")
        print(f"  4. delegation_mean_price_per_m2")
        print(f"  5. delegation_tier (1-4)")
        print(f"  6. governorate_price_ratio")
        print(f"  7. delegation_price_ratio")
        print(f"  8. delegation_luxury_density")
        
        # Sauvegarder toutes les stats
        self.location_stats = {
            'governorate_mean_price': gov_mean.to_dict(),
            'delegation_mean_price': deleg_mean.to_dict(),
            'district_mean_price': district_mean.to_dict(),
            'delegation_mean_price_per_m2': deleg_mean_m2.to_dict(),
            'delegation_tiers': delegation_tiers.to_dict(),
            'global_mean_price': global_mean,
            'governorate_price_ratio': gov_ratio.to_dict(),
            'delegation_price_ratio': deleg_ratio.to_dict(),
            'luxury_threshold': luxury_threshold,
            'delegation_luxury_density': deleg_luxury_density.to_dict()
        }
        
        return df
    
    # ==========================================
    # SAUVEGARDER/CHARGER LES STATS
    # ==========================================
    
    def save_location_stats(self, filepath='models/location_stats.pkl'):
        """Sauvegarde les stats de localisation"""
        import joblib
        joblib.dump(self.location_stats, filepath)
        print(f"\n Stats sauvegardées: {filepath}")
    
    @staticmethod
    def load_location_stats(filepath='models/location_stats.pkl'):
        """Charge les stats de localisation"""
        import joblib
        return joblib.load(filepath)


# ==========================================
# EXEMPLE D'UTILISATION
# ==========================================

def example_usage():
    """Exemple d'utilisation"""
    
    # Charger les données
    import json
    with open('cleaned_data.json', 'r') as f:
        data = json.load(f)
    df = pd.DataFrame(data['data'])
    
    # Créer l'engineer
    geo_engineer = GeographicFeatureEngineer(df)
    
    # Option 1: Créer toutes les features en une fois (RECOMMANDÉ)
    df_enhanced = geo_engineer.create_all_geographic_features()
    
    # Sauvegarder les stats
    geo_engineer.save_location_stats()
    
    # Maintenant df_enhanced contient 8 nouvelles features géographiques!
    print("\n DataFrame enrichi prêt pour l'entraînement!")
    print(f"   Nouvelles colonnes: {df_enhanced.shape[1] - df.shape[1]}")
    
    return df_enhanced


if __name__ == "__main__":
    example_usage()