# 🦠 COVID-19 Keşifsel Veri Analizi (EDA)

**Veri seti:** Our World in Data - COVID-19 (`owid-covid-data.csv`)

Bu notebook'ta COVID-19 pandemisini **dünya, kıta, ülke ve Türkiye** düzeyinde inceliyoruz. Her analiz hücresinin altında çıkan sonuçların yorumu, en sonda da genel yorumlar yer alıyor.

| | |
|---|---|
| 📂 Notebook dosyası | [`notebooks/covid19_eda.ipynb`](notebooks/covid19_eda.ipynb) |
| 🗂️ Veri seti | [Our World in Data - COVID-19 (Kaggle)](https://www.kaggle.com/datasets/caesarmario/our-world-in-data-covid19-dataset) |
| 🛠️ Araçlar | Python · pandas · NumPy · Matplotlib · Seaborn |

> Aşağıdaki kodlar Kaggle'da çalıştırılmıştır; çıktılar ve grafikler kodların gerçek çıktısıdır.

```python
# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session

# Use the kagglehub client library to attach Kaggle resources like competitions, datasets, and models to your session
# Learn more about kagglehub: https://github.com/Kaggle/kagglehub/blob/main/README.md

import kagglehub
# kagglehub.dataset_download('<owner>/<dataset-slug>')
```

```
/kaggle/input/datasets/caesarmario/our-world-in-data-covid19-dataset/owid-covid-data.csv
```

```python
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Veri setini okuyalım
df = pd.read_csv('/kaggle/input/datasets/caesarmario/our-world-in-data-covid19-dataset/owid-covid-data.csv', parse_dates=['date'])

print("Satır sayısı:", df.shape[0])
print("Sütun sayısı:", df.shape[1])
print("Tarih aralığı:", df['date'].min().date(), "-", df['date'].max().date())

df.head()
```

```
Satır sayısı: 350085
Sütun sayısı: 67
Tarih aralığı: 2020-01-01 - 2023-10-24
```

|    | iso_code   | continent   | location    | date       |   total_cases |   new_cases |   new_cases_smoothed |   total_deaths |   new_deaths |
|---:|:-----------|:------------|:------------|:-----------|--------------:|------------:|---------------------:|---------------:|-------------:|
|  0 | AFG        | Asia        | Afghanistan | 2020-01-03 |           nan |           0 |                  nan |            nan |            0 |
|  1 | AFG        | Asia        | Afghanistan | 2020-01-04 |           nan |           0 |                  nan |            nan |            0 |
|  2 | AFG        | Asia        | Afghanistan | 2020-01-05 |           nan |           0 |                  nan |            nan |            0 |
|  3 | AFG        | Asia        | Afghanistan | 2020-01-06 |           nan |           0 |                  nan |            nan |            0 |
|  4 | AFG        | Asia        | Afghanistan | 2020-01-07 |           nan |           0 |                  nan |            nan |            0 |

*(ilk 9 sütun gösteriliyor)*

```python
# Veri setinde ülkelerin yanında 'World', 'Europe' gibi toplam satırları da var
# Bunların continent değeri boş, ülke analizlerinde bunları ayıralım
ulkeler = df[df['continent'].notna()]
print("Ülke sayısı:", ulkeler['location'].nunique())
print("Toplam satırları:", df[df['continent'].isna()]['location'].unique().tolist())
```

```
Ülke sayısı: 243
Toplam satırları: ['Africa', 'Asia', 'Europe', 'European Union', 'High income', 'Low income', 'Lower middle income', 'North America', 'Oceania', 'South America', 'Upper middle income', 'World']
```

```python
# Eksik veri kontrolü
missing_data = ulkeler.isnull().sum()
missing_percent = (missing_data / len(ulkeler)) * 100
missing_table = pd.concat([missing_data, missing_percent], axis=1, keys=['Eksik Sayı', 'Eksik Oran (%)'])
print("Eksik Veri Raporu (en çok eksik olan 15 sütun):")
print(missing_table.sort_values('Eksik Oran (%)', ascending=False).head(15))
print()
print("Ana sütunlarda eksik oran (%):")
print(missing_percent[['total_cases', 'total_deaths', 'population', 'people_fully_vaccinated_per_hundred']].round(1))
```

```
Eksik Veri Raporu (en çok eksik olan 15 sütun):
                                         Eksik Sayı  Eksik Oran (%)
weekly_icu_admissions                        323215       96.939296
weekly_icu_admissions_per_million            323215       96.939296
excess_mortality                             321236       96.345750
excess_mortality_cumulative_absolute         321236       96.345750
excess_mortality_cumulative                  321236       96.345750
excess_mortality_cumulative_per_million      321236       96.345750
weekly_hosp_admissions                       310167       93.025913
weekly_hosp_admissions_per_million           310167       93.025913
total_boosters_per_hundred                   296904       89.048048
total_boosters                               296904       89.048048
icu_patients_per_million                     295805       88.718433
icu_patients                                 295805       88.718433
hosp_patients_per_million                    294518       88.332434
hosp_patients                                294518       88.332434
new_vaccinations                             280218       84.043549

Ana sütunlarda eksik oran (%):
total_cases                            11.3
total_deaths                           17.7
population                              0.0
people_fully_vaccinated_per_hundred    81.8
dtype: float64
```

**Yorum:** Veri setinde 243 ülke ve 2020-01-01 / 2023-10-24 aralığında 350.085 satır var. Yoğun bakım, hastane ve fazla ölüm sütunlarının %88-97'si boş, çünkü bu verileri sadece az sayıda ülke raporlamış. Vaka (%11) ve ölüm (%18) sütunları görece dolu. Aşı sütunu günlük satırlarda %82 eksik görünüyor; aşı verisi her gün değil aralıklı raporlandığı için analizde ülke bazında **maksimum** değeri kullanacağız.

```python
# Dünya genelinde toplam vaka ve ölüm
dunya = df[df['location'] == 'World']
son = dunya.dropna(subset=['total_cases']).iloc[-1]
print("Dünya Toplam Vaka:", f"{son['total_cases']:,.0f}")
print("Dünya Toplam Ölüm:", f"{son['total_deaths']:,.0f}")
print("Vaka zirvesi:", dunya.loc[dunya['new_cases_smoothed'].idxmax(), 'date'].date())
print("Ölüm zirvesi:", dunya.loc[dunya['new_deaths_smoothed'].idxmax(), 'date'].date())

# Günlük vaka ve ölümleri grafikle görelim (7 günlük ortalama)
fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
axes[0].plot(dunya['date'], dunya['new_cases_smoothed'], color='steelblue')
axes[0].set_title('Dünya - Günlük Yeni Vaka (7 Günlük Ortalama)')
axes[1].plot(dunya['date'], dunya['new_deaths_smoothed'], color='crimson')
axes[1].set_title('Dünya - Günlük Yeni Ölüm (7 Günlük Ortalama)')
plt.tight_layout()
plt.show()
```

```
Dünya Toplam Vaka: 771,407,061
Dünya Toplam Ölüm: 6,972,139
Vaka zirvesi: 2022-12-26
Ölüm zirvesi: 2021-01-28
```

![01_dunya_seyir](images/01_dunya_seyir.png)

**Yorum:** Dünyada toplam **771,4 milyon vaka** ve **6,97 milyon ölüm** kaydedilmiş. Ölümler en yüksek seviyeye **28 Ocak 2021**'de ulaşmış (günde ~14.700). Vakalarda ilk büyük zirve Ocak 2022'deki **Omicron** dalgası (günde ~3,4 milyon); ama bu dönemde ölümler 2021'in çok altında kalmış. Grafikteki en yüksek vaka noktası olan **Aralık 2022** sıçraması, Çin'in sıfır COVID politikasını bırakmasının ardından toplu raporlanan vakalardan kaynaklanıyor.

```python
# Kıtalara göre milyon kişi başına vaka ve ölüm
kitalar = ['Africa', 'Asia', 'Europe', 'North America', 'South America', 'Oceania']
kita = df[df['location'].isin(kitalar)].groupby('location')[['total_cases_per_million', 'total_deaths_per_million']].max()
kita = kita.sort_values('total_deaths_per_million', ascending=False)
print("Kıtalara Göre Milyon Kişi Başına Vaka ve Ölüm:")
print(kita.round(0))

# Görselleştirelim
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
sns.barplot(x=kita['total_cases_per_million'], y=kita.index, hue=kita.index, palette='Blues_r', legend=False, ax=axes[0])
axes[0].set_title('Milyon Kişi Başına Vaka')
axes[0].set_ylabel('')
sns.barplot(x=kita['total_deaths_per_million'], y=kita.index, hue=kita.index, palette='Reds_r', legend=False, ax=axes[1])
axes[1].set_title('Milyon Kişi Başına Ölüm')
axes[1].set_ylabel('')
plt.tight_layout()
plt.show()
```

```
Kıtalara Göre Milyon Kişi Başına Vaka ve Ölüm:
               total_cases_per_million  total_deaths_per_million
location                                                        
South America                 157573.0                    3105.0
Europe                        335367.0                    2792.0
North America                 207375.0                    2687.0
Oceania                       321933.0                     664.0
Asia                           63685.0                     346.0
Africa                          9191.0                     182.0
```

![02_kitalar](images/02_kitalar.png)

**Yorum:** Milyon kişi başına ölümde **Güney Amerika (3.105)** ilk sırada, onu **Avrupa (2.792)** ve **Kuzey Amerika (2.687)** izliyor. İlginç olan şu: Güney Amerika'da milyon başına vaka (157 bin) Avrupa'nın (335 bin) yarısı kadar, ama ölüm daha yüksek. Bu, Güney Amerika'da test sayısının düşük olduğunu (vakaların eksik yakalandığını) ve sağlık sisteminin daha çok zorlandığını gösteriyor. **Okyanusya**'da ise tersi var: vaka Avrupa kadar yüksek (322 bin) ama ölüm çok düşük (664), çünkü Avustralya ve Yeni Zelanda virusun yayılmasını aşılama sonrasına ve hafif seyreden Omicron dönemine ertelemiş. **Afrika**'nın çok düşük rakamlarında genç nüfusun yanında test ve kayıt eksikliği de etkili.

```python
# Ülke bazında özet tablo (nüfusu 1 milyonun üzerindeki ülkeler)
ozet = ulkeler.groupby('location').agg({'total_deaths_per_million': 'max', 'total_cases_per_million': 'max', 'people_fully_vaccinated_per_hundred': 'max', 'aged_65_older': 'first', 'median_age': 'first', 'gdp_per_capita': 'first', 'population': 'first'})
ozet = ozet[ozet['population'] >= 1_000_000]
print("Analize giren ülke sayısı:", len(ozet))

# Milyon kişi başına en çok ölüm görülen 10 ülke
top10 = ozet['total_deaths_per_million'].sort_values(ascending=False).head(10)
print("Milyon Kişi Başına En Çok Ölüm Görülen 10 Ülke:")
print(top10.round(0))

plt.figure(figsize=(9, 5))
sns.barplot(x=top10.values, y=top10.index, hue=top10.index, palette='rocket', legend=False)
plt.title('Milyon Kişi Başına En Çok Ölüm Görülen 10 Ülke')
plt.xlabel('Ölüm / Milyon')
plt.ylabel('')
plt.show()
```

```
Analize giren ülke sayısı: 164
Milyon Kişi Başına En Çok Ölüm Görülen 10 Ülke:
location
Peru                      6511.0
Bulgaria                  5664.0
Bosnia and Herzegovina    5059.0
Hungary                   4898.0
North Macedonia           4751.0
Georgia                   4575.0
Croatia                   4559.0
Slovenia                  4457.0
Czechia                   4087.0
Latvia                    3990.0
Name: total_deaths_per_million, dtype: float64
```

![03_top10_olum](images/03_top10_olum.png)

**Yorum:** Nüfusu 1 milyonun üzerindeki 164 ülke içinde en ağır etkilenen ülke **Peru (6.511 ölüm/milyon)**. Listenin geri kalanı neredeyse tamamen **Doğu Avrupa ve Balkan** ülkelerinden oluşuyor (Bulgaristan, Bosna-Hersek, Macaristan, Kuzey Makedonya, Hırvatistan...). Bu ülkelerin ortak özellikleri: yaşlı nüfus, zorlanan sağlık sistemleri ve düşük aşılama oranları (örneğin Bulgaristan'da tam aşılı oranı %30 civarında kaldı).

```python
# Türkiye analizi
tr = df[(df['location'] == 'Turkey') & (df['date'] <= '2022-12-31')]
tr_son = df[df['location'] == 'Turkey'].dropna(subset=['total_cases']).iloc[-1]
print("Türkiye Toplam Vaka:", f"{tr_son['total_cases']:,.0f}")
print("Türkiye Toplam Ölüm:", f"{tr_son['total_deaths']:,.0f}")
print("Tam aşılı nüfus (%):", ozet.loc['Turkey', 'people_fully_vaccinated_per_hundred'])
sira = ozet['total_deaths_per_million'].rank(ascending=False)['Turkey']
print(f"Milyon kişi başına ölümde {len(ozet)} ülke içinde {sira:.0f}. sırada")
print("Vaka zirvesi:", tr.loc[tr['new_cases_smoothed'].idxmax(), 'date'].date(), f"({tr['new_cases_smoothed'].max():,.0f}/gün)")
print("Ölüm zirvesi:", tr.loc[tr['new_deaths_smoothed'].idxmax(), 'date'].date(), f"({tr['new_deaths_smoothed'].max():,.0f}/gün)")

# Günlük vaka ve ölüm grafiği
fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
axes[0].plot(tr['date'], tr['new_cases_smoothed'], color='steelblue')
axes[0].set_title('Türkiye - Günlük Yeni Vaka (7 Günlük Ortalama)')
axes[1].plot(tr['date'], tr['new_deaths_smoothed'], color='crimson')
axes[1].set_title('Türkiye - Günlük Yeni Ölüm (7 Günlük Ortalama)')
plt.tight_layout()
plt.show()
```

```
Türkiye Toplam Vaka: 17,004,677
Türkiye Toplam Ölüm: 101,419
Tam aşılı nüfus (%): 62.31
Milyon kişi başına ölümde 164 ülke içinde 61. sırada
Vaka zirvesi: 2022-02-09 (103,375/gün)
Ölüm zirvesi: 2021-05-02 (356/gün)
```

![04_turkiye](images/04_turkiye.png)

**Yorum:** Türkiye'de **17 milyon vaka** ve **101.419 ölüm** kaydedilmiş; milyon kişi başına ölümde **164 ülke içinde 61. sırada**. Nüfusun **%62,3**'ü tam aşılanmış.
- **Ölüm zirvesi 2 Mayıs 2021** (günde 356): Aşılamanın henüz yaygınlaşmadığı bahar dalgası.
- **Vaka zirvesi 9 Şubat 2022** (günde 103 bin): Omicron dalgası. Vaka sayısı 2021'in 2 katına çıkmasına rağmen ölümler 2021 zirvesinin altında kalmış.
- **Veri notu:** Temmuz-Kasım 2020 arasında yalnızca semptomlu "hasta" sayısı açıklandığı için grafikte o dönem düz bir çizgi gibi görünüyor; Aralık 2020'deki sıçramanın bir kısmı bu raporlama değişikliğinden kaynaklanıyor.

```python
# Türkiye'yi benzer ülkelerle karşılaştıralım
ulke_listesi = ['Turkey', 'Germany', 'Italy', 'United Kingdom', 'Greece', 'Iran', 'Bulgaria']
karsilastirma = ozet.loc[ulke_listesi, ['total_deaths_per_million', 'people_fully_vaccinated_per_hundred', 'median_age', 'aged_65_older']]
print("Ülke Karşılaştırması:")
print(karsilastirma.sort_values('total_deaths_per_million', ascending=False).round(1))

plt.figure(figsize=(12, 5))
for ulke in ulke_listesi: d = df[df['location'] == ulke]; plt.plot(d['date'], d['total_deaths_per_million'], label=ulke, linewidth=3 if ulke == 'Turkey' else 1.5)
plt.title('Milyon Kişi Başına Toplam Ölüm - Türkiye ve Benzer Ülkeler')
plt.ylabel('Ölüm / Milyon')
plt.legend()
plt.show()
```

```
Ülke Karşılaştırması:
                total_deaths_per_million  people_fully_vaccinated_per_hundred  \
location                                                                        
Bulgaria                          5664.1                                 30.6   
Greece                            3617.9                                 73.6   
United Kingdom                    3412.6                                 75.2   
Italy                             3252.4                                 81.2   
Germany                           2098.8                                 76.2   
Iran                              1654.2                                 66.2   
Turkey                            1188.4                                 62.3   

                median_age  aged_65_older  
location                                   
Bulgaria              44.7           20.8  
Greece                45.3           20.4  
United Kingdom        40.8           18.5  
Italy                 47.9           23.0  
Germany               46.6           21.5  
Iran                  32.4            5.4  
Turkey                31.6            8.2
```

![05_turkiye_karsilastirma](images/05_turkiye_karsilastirma.png)

**Yorum:** Türkiye (**1.188 ölüm/milyon**) bu gruptaki tüm ülkelerden düşük; Almanya'nın yaklaşık yarısı, İtalya'nın üçte biri. Bunun en önemli nedeni **genç nüfus**: Türkiye'de medyan yaş **31,6** ve 65 yaş üstü oranı **%8,2**; İtalya'da ise medyan yaş **47,9**, 65+ oranı **%23**. Benzer genç nüfusa sahip **İran** (medyan yaş 32,4) da Türkiye'ye yakın bir seviyede. **Bulgaristan** ise yaşlı nüfus (44,7) ile düşük aşılama (%30,6) birleşince grubun açık ara en kötüsü olmuş (5.664). Yunanistan ve Bulgaristan'ın yaş profili benzer olsa da Yunanistan'da aşı oranı (%73,6) çok daha yüksek ve ölüm %36 daha düşük.

```python
# Yaşlı nüfus oranı ile ölüm arasındaki ilişki (Scatter + Regresyon çizgisi)
plt.figure(figsize=(10, 5))
sns.regplot(x='aged_65_older', y='total_deaths_per_million', data=ozet, scatter_kws={'alpha': 0.6, 'color': 'teal'}, line_kws={'color': 'crimson'})
plt.annotate('Türkiye', (ozet.loc['Turkey', 'aged_65_older'], ozet.loc['Turkey', 'total_deaths_per_million']), xytext=(10, 25), textcoords='offset points', arrowprops=dict(arrowstyle='->'), fontweight='bold')
plt.title('65 Yaş Üstü Nüfus Oranı ve Milyon Kişi Başına Ölüm')
plt.xlabel('65 Yaş Üstü Nüfus (%)')
plt.ylabel('Ölüm / Milyon')
plt.show()

# Değişkenler arası korelasyon (Heatmap)
korelasyon = ozet[['total_deaths_per_million', 'total_cases_per_million', 'aged_65_older', 'median_age', 'gdp_per_capita', 'people_fully_vaccinated_per_hundred']].corr()
print("Ölüm ile Korelasyonlar:")
print(korelasyon['total_deaths_per_million'].sort_values(ascending=False).round(2))

plt.figure(figsize=(8, 6))
sns.heatmap(korelasyon, annot=True, fmt='.2f', cmap='coolwarm', center=0)
plt.title('Korelasyon Isı Haritası')
plt.show()
```

![06_yas_olum](images/06_yas_olum.png)

```
Ölüm ile Korelasyonlar:
total_deaths_per_million               1.00
aged_65_older                          0.69
median_age                             0.69
total_cases_per_million                0.58
gdp_per_capita                         0.28
people_fully_vaccinated_per_hundred    0.25
Name: total_deaths_per_million, dtype: float64
```

![07_korelasyon](images/07_korelasyon.png)

**Yorum:** Ölüm oranıyla en güçlü ilişki **65 yaş üstü nüfus oranı (0,69)** ve **medyan yaş (0,69)**. Yani yaşlı nüfusu fazla olan ülkeler çok daha ağır etkilenmiş. Scatter grafiğinde **Türkiye regresyon çizgisinin tam üzerinde** duruyor: Türkiye'nin ölüm oranı, yaş yapısına göre beklenen seviyede.

**Dikkat:** Aşı oranı ölümle *pozitif* korelasyon gösteriyor (0,25). Bu, aşının ölümü artırdığı anlamına gelmez! Heatmap'te aşı oranının yaşla da ilişkili olduğu görülüyor (0,45-0,60): Aşılamada önde olan ülkeler aynı zamanda yaşlı ülkeler ve ölümlerin çoğu aşıdan *önce* 2020-2021'de yaşanmış. Bu bir **karıştırıcı değişken** örneği; **korelasyon nedensellik değildir**. Aşının gerçek etkisini görmek için bir sonraki hücrede aynı dönemi (2022) karşılaştıracağız.

```python
# Aşılamanın etkisi: Aşı oranına göre vaka başına ölüm oranı (2022 yılı)
y2022 = ulkeler[ulkeler['date'].dt.year == 2022]
asi = y2022.groupby('location').agg(vaka=('new_cases', 'sum'), olum=('new_deaths', 'sum'), asi_orani=('people_fully_vaccinated_per_hundred', 'max'))
asi = asi[(asi['vaka'] > 10000) & asi['asi_orani'].notna()]
asi['olum_orani'] = asi['olum'] / asi['vaka'] * 100
asi['asi_grubu'] = pd.cut(asi['asi_orani'], bins=[0, 30, 60, 100], labels=['%30 altı', '%30-60', '%60 üstü'])

sonuc = asi.groupby('asi_grubu', observed=True)['olum_orani'].agg(['median', 'count'])
print("Aşı Grubuna Göre Vaka Başına Ölüm Oranı (%):")
print(sonuc.round(2))

plt.figure(figsize=(7, 4))
sns.barplot(x=sonuc.index.astype(str), y=sonuc['median'].values, hue=sonuc.index.astype(str), palette='Greens', legend=False)
plt.title('Aşı Oranına Göre Vaka Başına Ölüm Oranı (2022, Medyan)')
plt.xlabel('Tam Aşılı Nüfus Oranı')
plt.ylabel('Vaka Başına Ölüm (%)')
plt.show()
```

```
Aşı Grubuna Göre Vaka Başına Ölüm Oranı (%):
           median  count
asi_grubu               
%30 altı     0.81     24
%30-60       0.58     51
%60 üstü     0.24     84
```

![08_asi_etkisi](images/08_asi_etkisi.png)

## Yorumlar

### 1. Pandeminin Genel Seyri
- Dünya genelinde **771,4 milyon vaka** ve **6,97 milyon ölüm** kaydedilmiş.
- Ölümler en yüksek seviyeye **Ocak 2021**'de ulaşmış. **Omicron dönemindeki (2022)** vaka patlamasına rağmen ölümler çok daha düşük kalmış.

### 2. Kıtalar ve Ülkeler
- Milyon kişi başına ölümde **Güney Amerika (3.105)**, **Avrupa (2.792)** ve **Kuzey Amerika (2.687)** ilk üç sırada. Afrika'nın düşük rakamlarında kayıt eksikliği de etkili.
- En ağır etkilenen ülke **Peru (6.511/milyon)**; ilk 10'un geri kalanı Doğu Avrupa ve Balkan ülkeleri.

### 3. Türkiye
- **17 milyon vaka**, **101.419 ölüm**; milyon kişi başına ölümde **164 ülke içinde 61. sıra**.
- Türkiye'nin oranı (1.188/milyon) Avrupa ülkelerinin çok altında. Ana neden **genç nüfus** (medyan yaş 31,6; 65+ oranı %8,2).
- Scatter grafiğinde Türkiye regresyon çizgisinin üzerinde: ölüm oranı yaş yapısına göre **beklenen seviyede**.

### 4. Ölümü Etkileyen Faktörler
- Ölümle en güçlü ilişkili değişkenler **65 yaş üstü oranı (0,69)** ve **medyan yaş (0,69)**.
- Aşı oranının ölümle pozitif korelasyonu (0,25) bir **karıştırıcı değişken** örneği: Korelasyon nedensellik değildir.

### 5. Aşılamanın Etkisi
- 2022'de aşı oranı **%60'ın üstündeki 84 ülkede** vaka başına ölüm **%0,24**, **%30'un altındaki 24 ülkede** ise **%0,81**.
- Yani aşılama yüksek ülkelerde vaka başına ölüm **yaklaşık 3,4 kat daha düşük**.

### 6. Veri Temizliği İçin Çıkarımlar
- Yoğun bakım, hastane ve fazla ölüm sütunlarının **%88-97'si eksik**; bu sütunlar dikkatli kullanılmalı.
- `World`, `Europe` gibi **toplam satırları** ülke analizlerinden çıkarılmalı, yoksa sayılar iki kez hesaplanır.

### 7. Makine Öğrenmesi İçin Çıkarım
- Bir ülkenin ölüm oranını tahmin eden bir model kursaydık en önemli özellikler **yaş değişkenleri** ve **aşı oranı** olurdu.
- Zaman serisi verisiyle **ARIMA / Prophet** gibi modellerle vaka tahmini yapılabilir, ülkeler **K-Means** ile kümelenebilir.

---
## Çalıştırma

**Kaggle'da:** *Create → New Notebook → File → Import Notebook* ile `notebooks/covid19_eda.ipynb` dosyasını yükle, *Add Input* ile veri setini ekle ve *Run All* de.

**Kendi bilgisayarında:** `pip install -r requirements.txt`, veri setini Kaggle'dan indir ve notebook'taki dosya yolunu kendi yoluna göre değiştir.

## Veri kaynağı

Our World in Data COVID-19 veri seti ([GitHub](https://github.com/owid/covid-19-data)). Kaggle'daki kopyası Mario Caesar tarafından paylaşılmıştır.
