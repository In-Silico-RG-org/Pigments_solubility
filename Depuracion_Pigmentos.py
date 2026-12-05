#!/usr/bin/env python
# coding: utf-8

# # Depuración de pigmentos con logS experimental
# 
# ## Propósito
# Partir de `Pigmentos_con_LogS_Consolidado.csv` (851 filas: AqSolDB + ChEMBL + COCONUT) y obtener, paso a paso, un conjunto depurado de **220 pigmentos** (150 flavonoides, 50 quinonas y 20 carotenoides) con su logS y 7 descriptores moleculares, listo para modelado QSPR.
# 
# ## Qué hace (resumen del embudo)
# 1. Unifica las etiquetas de familia (`Flavonoide` y `Flavonoides` son lo mismo).
# 2. **Elimina estereoisómeros, isótopos y variantes duplicadas:** las filas con los mismos 14 primeros caracteres del InChIKey (capa de conectividad) se colapsan en una sola estructura; se conserva la primera fila del grupo como representante.
# 3. Quita las estructuras fuera de alcance: familias distintas de las tres modeladas (clorofilas/tetrapirroles), sales y especies cargadas, falsas quinonas (sin carbonilo en anillo) y logS **discordante** (rango entre fuentes > 1,0 unidades log).
# 4. logS = media de todos los valores experimentales de la estructura; SMILES canónico de RDKit; 7 descriptores de RDKit.
# 5. Asigna `ID`, `grupo_cv`, `logS_dudoso` y `clasificacion_dudosa`.
# 
# ## Qué es regla y qué es registro de curación
# Los pasos 1–4 son reglas automáticas. En el paso 5, `grupo_cv`, `logS_dudoso`, `clasificacion_dudosa` y la numeración `ID` provienen de **registros de curación definidos manualmente** (sección 6), no de una regla calculada.

# In[1]:


from pathlib import Path
import warnings
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, Crippen, Lipinski, rdMolDescriptors as rd

RDLogger.DisableLog('rdApp.*'); warnings.filterwarnings('ignore')
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 30)

ENTRADA    = Path('Pigmentos_con_LogS_Consolidado.csv')
SALIDA     = Path('Pigmentos_curados.csv')
DISCORDANCIA_MAX = 1.0                                # rango máximo permitido de logS entre fuentes
FAMILIAS = ['Flavonoides', 'Quinonas', 'Carotenoides']
FEATS = ['MolLogP', 'MolWt', 'TPSA', 'NumHDonors', 'NumRotatableBonds', 'AromaticProportion', 'FractionCSP3']
assert ENTRADA.exists(), f'Falta {ENTRADA} en {Path.cwd()}'
print('RDKit listo. Entrada:', ENTRADA)

# ## 1. Cargar y unificar familias
# **Qué hace.** Lee el consolidado, crea la clave de conectividad (`conn` = 14 primeros caracteres del InChIKey) y pasa las etiquetas de familia a plural. **Qué esperar.** 851 filas y 246 claves de conectividad distintas.

# In[2]:


raw = pd.read_csv(ENTRADA)
raw['conn'] = raw['InChIKey'].str[:14]
raw['Familia'] = raw['Familia'].map(lambda f: f if f.endswith('s') else f + 's')
raw['valores'] = raw['logS_experimental_por_fuente'].map(lambda s: [float(x.split(':')[-1]) for x in s.split(';')])
print(f'{len(raw)} filas | {raw.conn.nunique()} estructuras distintas (conectividad)')
print(raw.Familia.value_counts().to_string())

# ## 2. Eliminar estereoisómeros, isótopos y duplicados
# **Qué hace.** Agrupa por `conn`. Cada grupo reúne estereoisómeros, variantes isotópicas, formas cargadas y duplicados de la misma estructura. De cada grupo se guarda: el representante (**primera fila**, que es el que conserva el archivo curado en los 220 casos), el número de variantes, **todos** los valores de logS de todas las fuentes, y su rango. **Qué esperar.** Una tabla de 246 filas, una por estructura.

# In[3]:


grupos = (raw.groupby('conn', sort=False)
            .agg(InChIKey=('InChIKey', 'first'), SMILES=('SMILES', 'first'), Familia=('Familia', 'first'),
                 n_variantes=('conn', 'size'), valores=('valores', lambda s: [v for vs in s for v in vs]))
            .reset_index())
from decimal import Decimal, ROUND_HALF_UP
def media4(v):   # media de todos los valores; 4 decimales, empates hacia fuera (-7,03835 -> -7,0384)
    return float(Decimal(repr(round(float(np.mean(v)), 10))).quantize(Decimal('0.0001'), rounding=ROUND_HALF_UP))
grupos['logS'] = grupos['valores'].map(media4)
grupos['rango_logS'] = grupos['valores'].map(lambda v: max(v) - min(v))
print(f'{len(raw)} filas -> {len(grupos)} estructuras únicas ({len(raw) - len(grupos)} filas eliminadas por ser estereoisómeros/duplicados)')
print('Grupos con más de una variante:', int((grupos.n_variantes > 1).sum()), '| mayor grupo:', int(grupos.n_variantes.max()))

# ## 3. Filtros de alcance y de calidad
# **Qué hace.** Marca cada estructura con el **primer** motivo de exclusión que cumpla, en este orden: (1) familia fuera de Flavonoides/Quinonas/Carotenoides; (2) sal o especie cargada (punto en el SMILES o carga neta ≠ 0); (3) etiquetada quinona pero **sin carbonilo en anillo** (no es quinona ni antrona); (4) logS discordante (rango entre todas las fuentes > `DISCORDANCIA_MAX`). **Qué esperar.** 246 → 220 con el desglose por motivo; además se comprueba que ninguna de las 220 conservadas incumple una regla.

# In[4]:


CARBONILO_EN_ANILLO = Chem.MolFromSmarts('[#6;R]=O')
def carga_o_sal(smi):
    # sal (varios fragmentos) o carga NETA distinta de cero; un N-óxido/zwitterión neutro no cuenta
    return ('.' in smi) or Chem.GetFormalCharge(Chem.MolFromSmiles(smi)) != 0
def sin_carbonilo(smi):
    return not Chem.MolFromSmiles(smi).HasSubstructMatch(CARBONILO_EN_ANILLO)

def motivo(r):
    if r.Familia not in FAMILIAS: return '1. Familia fuera de alcance (clorofilas/tetrapirroles)'
    if carga_o_sal(r.SMILES): return '2. Sal o especie cargada'
    if r.Familia == 'Quinonas' and sin_carbonilo(r.SMILES): return '3. Falsa quinona (sin carbonilo en anillo)'
    if r.rango_logS > DISCORDANCIA_MAX: return f'4. logS discordante (rango > {DISCORDANCIA_MAX})'
    return 'conservado'

grupos['motivo'] = grupos.apply(motivo, axis=1)
embudo = grupos.motivo.value_counts().sort_index()
print(embudo.to_string())
cur_df = grupos[grupos.motivo == 'conservado'].copy()
print(f'\nEstructuras conservadas: {len(cur_df)}')
print(cur_df.Familia.value_counts().to_string())
print(f'Rango máximo de logS entre fuentes en los conservados: {cur_df.rango_logS.max():.3f} (<= {DISCORDANCIA_MAX})')

# ## 4. SMILES canónico y descriptores
# **Qué hace.** Re-escribe el SMILES con el canónico de RDKit (forma aromática en minúscula) y calcula los 7 descriptores (`MolLogP` Crippen, `MolWt`, `TPSA`, `NumHDonors` Lipinski, `NumRotatableBonds`, `AromaticProportion` = átomos aromáticos / átomos pesados, `FractionCSP3`), redondeados a 4, 3, 2, 0, 0, 4 y 4 decimales. **Qué esperar.** Una tabla con 220 filas sin valores faltantes.

# In[5]:


def canonico(smi): return Chem.MolToSmiles(Chem.MolFromSmiles(smi))
def calcular(smi):
    m = Chem.MolFromSmiles(smi); n = m.GetNumHeavyAtoms()
    return {'MolLogP': Crippen.MolLogP(m), 'MolWt': Descriptors.MolWt(m), 'TPSA': rd.CalcTPSA(m),
            'NumHDonors': Lipinski.NumHDonors(m), 'NumRotatableBonds': rd.CalcNumRotatableBonds(m),
            'AromaticProportion': sum(a.GetIsAromatic() for a in m.GetAtoms()) / n, 'FractionCSP3': rd.CalcFractionCSP3(m)}

cur_df['SMILES'] = cur_df['SMILES'].map(canonico)
desc = pd.DataFrame([calcular(s) for s in cur_df['SMILES']], index=cur_df.index).round(
    {'MolLogP': 4, 'MolWt': 3, 'TPSA': 2, 'AromaticProportion': 4, 'FractionCSP3': 4})
cur_df = pd.concat([cur_df, desc], axis=1)
assert cur_df[FEATS + ['logS']].notna().all().all()
cur_df[FEATS + ['logS']].describe().T.round(3)

# ## 5. Orden y numeración (`ID`)
# **Qué hace.** Ordena por InChIKey. El `ID` es `P` + posición (3 cifras) dentro de una lista de **233** estructuras ordenadas por conectividad: las 220 conservadas más 13 identificadores reservados (sección 6), por lo que la numeración final tiene 13 huecos. **Qué esperar.** IDs de P002 a P233.

# ## 6. Registros de curación
# **Qué hace.** Define las tablas de curación definidas manualmente:
# - `EXTRA_ID`: 13 claves de conectividad cuyo número de `ID` queda reservado (sin fila en la salida).
# - `GRUPO_CV`: grupo para validación cruzada agrupada (1–205).
# - `LOGS_DUDOSO` (28) y `CLASIFICACION_DUDOSA` (20): marcas de curación manual sobre la confiabilidad del logS y de la clasificación de familia.

# In[6]:


EXTRA_ID = ['AELQFIANZRYKMS', 'CDPVTTUTHBLUJO', 'HAPOJKSPCGLOOD', 'HKMTVMBEALTRRR', 'JCUTYNBHJZTKIY', 'KLYNMACTAOTXAE', 'LYPFDBRUNKHDGX', 'MFAGGRNFQCMCMB', 'NIHNNTQXNPWCJQ', 'SSBIZBFYZMBUHB', 'XMXQLBVVSBLNQO', 'YEACXAZZQQGNIZ', 'ZAHQPTJLOCWVPG']
GRUPO_CV = {'AFHJQYHRLPMKHU': 8, 'AIGAZQPHXLWMOJ': 163, 'AOJJSUZBOXZQNB': 18, 'APAJFZPFBHMFQR': 41, 'APKFDSVGJQXUKY': 21, 'AQXYVFBSOOBBQV': 38, 'ARAUWVOHHMOSAF': 166, 'AYJXHIDNNLJQDT': 28, 'AYMYWHCQALZEGT': 65, 'AYUNIORJHRXIBJ': 75, 'AZQWKYJCGOJGHM': 20, 'BBNQQADTFFCFGB': 31, 'BEXPKGWBRBLIIC': 76, 'BHQURWVVUKBNJG': 62, 'BKUXSDULXRCZKA': 131, 'BOKKMPUHQGPITK': 165, 'BQCFSEREEIJYBJ': 119, 'BQPYWEBQTWYRLD': 46, 'BTLXPCBPYBNQNR': 51, 'BVLNYKGREFINOJ': 187, 'CDUHALQCNNXEAK': 168, 'CFWXDCPSNQBESG': 167, 'CJJNNHQPTBWPRQ': 134, 'CLFLZTLBCPAWGZ': 156, 'CLSKPUZARHHYIQ': 12, 'CMDAFIAGTOCRGL': 90, 'CRDNMYFJWFXOCH': 86, 'CRIGTVCBMUKRSL': 136, 'CSFWPUWCSPOLJW': 29, 'CSTRBRUZBLYKBT': 173, 'CVVZABUIWLZWGV': 73, 'CXUDYUAPKWNMAJ': 198, 'DGQLVPJVXFOQEV': 6, 'DJSISFGPUUYILV': 16, 'DPHUWDIXHNQOSY': 53, 'DQKKUVSYKRLEBM': 138, 'DTIKWHQPZZTVNN': 197, 'DXDRHHKMWQZJHT': 88, 'DZUGQKPXLVAAFM': 148, 'FCDLCPWAQCPTKC': 30, 'FCOLBADQDVFCOC': 184, 'FHKOQVPZGGTUPA': 155, 'FHNRZEKSEJJZJK': 196, 'FMZXFFXOKZSIMV': 5, 'FNSJDKLLKFGYFJ': 101, 'FPIPGXGPPPQFEQ': 195, 'FRASJONUBLZVQX': 33, 'FXIMIJCGTDGDFQ': 61, 'FXNFHKRTJBSTCS': 76, 'FZWIGGXZAHXJQJ': 144, 'GCDBEYOJCZLKMC': 51, 'GEFCCMOBNZEMSQ': 135, 'GFDQFAHLYHQQLT': 60, 'GGFFBRRZAKLGFX': 57, 'GOUBWYZPBMLTHG': 185, 'GPGOCTLAUAHUQO': 96, 'GPQLHGCIAUEJQK': 98, 'GQQSEDLJEKUOJL': 182, 'GRKNNYPOHUUKPG': 200, 'GUEIZVNYDFNHJU': 42, 'GVJBRCDEFJJHLG': 192, 'HENINOYGWAYZHM': 118, 'HIINIOLNGCQCSM': 170, 'HIRRBSNVOZJIRF': 179, 'HJOVHMDZYOCNQW': 59, 'HKFAFUVIDPFDQW': 164, 'HNZUNIKWNYHEJJ': 159, 'HQKLXELFMXDHFO': 115, 'HSFBASHMWRAFEN': 188, 'HYXITZLLTYIPOF': 171, 'IDWRZXABQHIHJA': 94, 'IDYKVDXTVDWTQW': 151, 'IFZOCPGRPALTGC': 199, 'IHFBPDAQLQOCBX': 78, 'IKGXIBQEEMLURG': 1, 'IKIIZLYTISPENI': 19, 'IKMDFBPHZNJCSN': 36, 'IVVRHKAPWWQYGY': 114, 'IWTORDMFPIOXBT': 111, 'IWXKDLKUMGGABM': 64, 'IYLTWWKPIYTJAW': 137, 'JDLXBJCDQKJUFL': 74, 'JGPMMRGNQUBGND': 133, 'JIGJVNPZELITEY': 52, 'JQUHMSXLZZWRHU': 107, 'JRJBVWJSTHECJK': 149, 'JSFUMBWFPQSADC': 22, 'JTGPKNQWLUXLDF': 176, 'JVXZRQGOGOXCEC': 54, 'JXJIQCXXJGRKRJ': 145, 'JZQOJFLIJNRDHK': 143, 'KBQNNNWZPPSNIJ': 130, 'KEQHJBNSCLWCAE': 35, 'KHSASJREAHHPFN': 193, 'KLLIVCPQDTYMLC': 190, 'KLMWJMQPXZVXQV': 203, 'KLNBBKIODNMWNW': 81, 'KUCQYCKVKVOKAY': 194, 'KXPQYWKYYDYOCQ': 76, 'KZNIFHPLKGYRTM': 76, 'LCAWNFIFMLXZPQ': 96, 'LCNDCOGCFKDSAX': 110, 'LGMBNMVXESGKNH': 39, 'LMWNGLDCJDIIBR': 160, 'LPUQZUKJBKEPOU': 183, 'LTVDFSLWFKLJDQ': 201, 'MBNGWHIJMBWFHU': 77, 'MSFORAYTBARFHE': 87, 'MSYLDYJPOGPKHC': 152, 'NFXTZLQCVNTSMH': 50, 'NJWGQARXZDRHCD': 93, 'NKVZRDPYVMAZNO': 95, 'NQVBCGTZRWHVSY': 175, 'NRHNUJPDNSWXBH': 113, 'NTQIZRRAUVNLTO': 126, 'NTWNXAMFMHTPEG': 109, 'NWIBSHFKIJFRCO': 2, 'NXBNYUSXDBHELA': 117, 'NZRRECYUCGBXMQ': 154, 'NZSFZLGJUNOXKE': 116, 'OARJIBGTOHFRLX': 180, 'OBGBGHKYJAOXRR': 32, 'OBLNWSCLAYSJJR': 27, 'OENHQHLEOONYIE': 205, 'OLGLRGBQAWHJNG': 172, 'OOARPEQPBAKJJP': 126, 'OVDHHBSXPFXYPD': 139, 'OZPMKAZMPNDLKX': 80, 'PANBLRFOYVHJJW': 55, 'PCASYCDAFSQVQH': 128, 'PDRMQYDKNKWWAD': 125, 'PIBAGQOTQRQCHO': 202, 'PJHBXFNXVPBOAI': 26, 'PKRBGTILDXYFLP': 169, 'PLTGBUPHJAKFMA': 120, 'POIARNZEYGURDG': 129, 'PPCHTBBOSVKORE': 157, 'PSQYTAPXSHCGMF': 140, 'PUKWIVZFEZFVAT': 153, 'PWIGYBONXWGOQE': 23, 'PZEAOQXWJLQEHR': 181, 'QBEMFIPNKBLVKC': 155, 'QBPFLULOKWLNNW': 40, 'QCDYOIZVELGOLZ': 111, 'QEXKRCJFEQQDDO': 89, 'QGTBKSTUWGAYSX': 127, 'QGVSWKWCURACSC': 68, 'QJJDNZGPQDGNDX': 147, 'QLKUZIJSYSSHPA': 146, 'QQBSPLCHDUCBNM': 83, 'QRRPMGJBUSEVGH': 13, 'QTQAWLPCGQOSGP': 67, 'QZPQTZZNNJUOLS': 92, 'RGCKGOZRHPZPFP': 43, 'RIRRKCNYYGLJIE': 108, 'ROVIHJPPHCEMDJ': 123, 'RPMNUQRUHXIGHK': 7, 'RQJGBVDTAFXEIJ': 82, 'RSIPYHXYXORKLW': 142, 'RTZKJDOHYVQXGI': 4, 'RXWRBTXXJHQWMX': 47, 'RZVHIXYEVGDQDX': 70, 'SENUUPBBLQWHMF': 25, 'SFXVRNRSRKABOY': 3, 'SGAWOGXMMPSZPB': 71, 'SJEBAWHUJDUKQK': 102, 'SSMAFYAMAYEXLB': 112, 'TTXKBCYRNKQLGE': 37, 'TUUXBSASAQJECY': 162, 'TUVJEEHEJSLCQE': 49, 'TZBVLHJNNKGEDS': 85, 'UDPXIEUTIPNLKC': 105, 'UEVKKTHMHKFQRT': 204, 'UGNWTBMOAKPKBL': 72, 'UHEPJGULSIKKTP': 58, 'ULAWDEKTTIYVFZ': 131, 'ULAWEOWOXLQMRH': 124, 'UOFUGLTYJUVSGL': 45, 'UUIBXPWHRYAEKM': 151, 'UUQJTIHOVGMQIH': 100, 'UWARRXZVZDFPQU': 79, 'UZFLPKAIBPNNCA': 136, 'VMKJUNSTRDDBDB': 106, 'VPKMGDRERYMTJX': 150, 'VPYUSXZYMVRPRZ': 155, 'VRFSIJCJAKYWNR': 189, 'VUGRLRAUZWGZJP': 15, 'VWZBHIUJSIXBNL': 177, 'WATBTMOLFBEXOZ': 84, 'WBZGJDJREGTHSK': 11, 'WCLWQRRWNLIMTE': 121, 'WEPBGSIAWZTEJR': 56, 'WIIYQYWAPDCDNA': 132, 'WPICPWIIIBCXCV': 10, 'WVYXNIXAMZOZFK': 14, 'XAYJJRYBLNWGML': 17, 'XEJGJTYRUWUFFD': 122, 'XFJHBOPAJNRCRQ': 174, 'XLTFNNCXVBYBSX': 97, 'XOGPDSATLSAZEK': 48, 'XUCLCXLEARIZOI': 66, 'XVMMEYCPXZYLAI': 79, 'XYXVVDGNOBODDO': 174, 'YFVGIJBUXMQFOF': 9, 'YJDSHSSMZYNEPP': 34, 'YOQZNGSWXLBCDI': 191, 'YQOLTKHWGNJSMF': 131, 'YRNFLVUMZIRYKY': 104, 'YSJLYFKBQPLLIP': 178, 'YXOLAZRVSSWPPT': 44, 'YYTUAOMKIJQQND': 186, 'YYVYAPXYZVYDHN': 91, 'ZEFPBRXFTPPLJS': 24, 'ZFEGLYHROKAIFG': 161, 'ZFTUAUNLOCNOPR': 158, 'ZIEWAMOXCOLNSJ': 69, 'ZIIAJIWLQUVGHB': 99, 'ZKTICNGJSMCNQK': 103, 'ZLCUIOWQYBYEBG': 63, 'ZSKKLIBXDRBAJC': 141}
LOGS_DUDOSO = set(['AYJXHIDNNLJQDT', 'CRIGTVCBMUKRSL', 'GUEIZVNYDFNHJU', 'HJOVHMDZYOCNQW', 'HNZUNIKWNYHEJJ', 'JRJBVWJSTHECJK', 'JXJIQCXXJGRKRJ', 'JZQOJFLIJNRDHK', 'KLLIVCPQDTYMLC', 'LMWNGLDCJDIIBR', 'MBNGWHIJMBWFHU', 'NJWGQARXZDRHCD', 'NQVBCGTZRWHVSY', 'OENHQHLEOONYIE', 'POIARNZEYGURDG', 'PSQYTAPXSHCGMF', 'PUKWIVZFEZFVAT', 'QJJDNZGPQDGNDX', 'RZVHIXYEVGDQDX', 'SGAWOGXMMPSZPB', 'SJEBAWHUJDUKQK', 'UGNWTBMOAKPKBL', 'UHEPJGULSIKKTP', 'UZFLPKAIBPNNCA', 'VPKMGDRERYMTJX', 'XEJGJTYRUWUFFD', 'XOGPDSATLSAZEK', 'YXOLAZRVSSWPPT'])
CLASIFICACION_DUDOSA = set(['AFHJQYHRLPMKHU', 'APKFDSVGJQXUKY', 'AYJXHIDNNLJQDT', 'CRIGTVCBMUKRSL', 'FPIPGXGPPPQFEQ', 'HJOVHMDZYOCNQW', 'HNZUNIKWNYHEJJ', 'JRJBVWJSTHECJK', 'JXJIQCXXJGRKRJ', 'JZQOJFLIJNRDHK', 'LMWNGLDCJDIIBR', 'POIARNZEYGURDG', 'PSQYTAPXSHCGMF', 'PUKWIVZFEZFVAT', 'QJJDNZGPQDGNDX', 'SGAWOGXMMPSZPB', 'UHEPJGULSIKKTP', 'UZFLPKAIBPNNCA', 'VPKMGDRERYMTJX', 'XEJGJTYRUWUFFD'])
print(len(EXTRA_ID), 'extra |', len(GRUPO_CV), 'grupo_cv |', len(LOGS_DUDOSO), 'logS dudoso |', len(CLASIFICACION_DUDOSA), 'clasificación dudosa')

# In[7]:


universo = sorted(set(cur_df.conn) | set(EXTRA_ID))
assert len(universo) == 233
pos = {k: i + 1 for i, k in enumerate(universo)}
cur_df['ID'] = cur_df.conn.map(lambda k: f'P{pos[k]:03d}')
cur_df['grupo_cv'] = cur_df.conn.map(GRUPO_CV)
cur_df['logS_dudoso'] = cur_df.conn.isin(LOGS_DUDOSO)
cur_df['clasificacion_dudosa'] = cur_df.conn.isin(CLASIFICACION_DUDOSA)
assert cur_df.grupo_cv.notna().all()
cur_df['grupo_cv'] = cur_df['grupo_cv'].astype(int)

COLUMNAS = ['ID', 'InChIKey', 'SMILES', 'Familia', 'grupo_cv', 'logS_dudoso', 'clasificacion_dudosa'] + FEATS + ['logS']
depurados = cur_df.sort_values('InChIKey')[COLUMNAS].reset_index(drop=True)
depurados.to_csv(SALIDA, index=False)
print(f'Guardado: {SALIDA} ({len(depurados)} filas, {depurados.shape[1]} columnas)')
depurados.head()

# In[ ]:



