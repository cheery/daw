# `daw-instrument` — Neuroverkkopohjainen Super-Instrumentti (ACE-Step 1.5 Instruction Tuning)

## 1. Visio ja ydinongelma

Perinteiset kokonaisbiisimallit (ACE-Step, YuE2, Suno) tuottavat elävää ääntä, mutta niissä **sävellys/nuotit** ja **sointiväri (timbre)** ovat erottamattomasti yhdessä: kun yrität korjata yhtä fraasia tai vaihtaa soitinta, kappale muuttuu alta. Perinteiset samplerit/syntikat (FluidSynth, SFZ, VST) taas tottelevat MIDI:ä täsmällisesti, mutta vaativat valtavia soitinkohtaisia kirjastoja eivätkä kykene tuottamaan vapaasti ääniä laulusta puhaltimiin ja jousiin.

**Tavoite:** Muokata jäädytetystä `acestep-v15-base` (2B DiT) -mallista kevyt **LoRA / adapteri -instruction-tunattu super-instrumentti**, jossa on **kaksi täysin erotettua syötettä**:

| Input | Rooli | Toteutus ACE-Step 1.5:ssä |
|---|---|---|
| **Input 1 — Timbre / Identiteetti** | *Minkälaista ääntä* tuotetaan (viulu, trumpetti, särökitara, suomalainen baritonilaulaja...) | `reference_audio` (`refer_audio_acoustic_hidden_states_packed`, **ei aikalukittu**) + `caption` (`text_hidden_states`) |
| **Input 2 — Esitys / Kontrolli** | *Täsmälleen mitä* soitetaan/lauletaan *mihinkin kohtaan* | Deterministinen neutraali **Guide Audio** (MIDI:stä tai F0+RMS-käyrästä) → Oobleck VAE → `src_latents [T, 64]` (**25 Hz / 40 ms**, `is_covers=False`) + `lyrics` (`lyric_hidden_states`) |
| **Output** | Puhdas, ilmeikäs **yksittäinen soolostemmi** lukittuna tarkasti Input 2:n sävelkorkeuteen ja ajoitukseen — ilman ei-toivottua taustabändiä | `target_latents [T, 64]` → 48 kHz stereoaudio |

### Miksi juuri ACE-Step 1.5 (`acestep-v15-base`)?
1. **Olemassa oleva äänikartta ja suomen kieli:** Malli tuntee jo laajan kirjon akustisia ja elektronisia soittimia sekä osaa jo laulaa suomeksi. Matalarankisella LoRA-sovituksella (`r=16..32`) opetetaan vain *reititys* (timbre Input 1:stä, nuotit Input 2:sta) rikkomatta perusmallin akustista tietoa.
2. **Valmiit konditiointikanavat koodissa:** `modeling_acestep_v15_base.py` (`prepare_condition` & `forward`) ottaa jo suoraan `src_latents [B, T, 64]`, `chunk_masks [B, T, 1]`, `is_covers=False` (ohittaa 5 Hz:n häviöllisen FSQ-pullonkaulan!), `refer_audio_acoustic_hidden_states_packed`, `text_hidden_states` ja `lyric_hidden_states`.
3. **Valmis treeni- ja latausputki:** ACE-Step 1.5:n `PreprocessedTensorDataset` (`acestep/training/data_module.py`) tukee suoraan esilaskettuja `.pt`-tensoreita (`target_latents`, `context_latents [T, 65]`, `encoder_hidden_states`, `encoder_attention_mask`, `attention_mask`), PEFT LoRA -injektiota (`q_proj`, `k_proj`, `v_proj`, `o_proj`) ja välitöntä `load_lora`-latausta paikalliselle Intel Arc XPU:lle.

---

## 2. Keskeiset suunnitteluperiaatteet

### 2.1 Erottelun pakottaminen treenissä (Disentanglement)
Jotta malli ei voi fuskata kopioimalla melodiaa referenssiäänestä, jokainen treenipari rakennetaan tiukalla säännöllä:
1. **Eri aikakohta / eri kappale referenssille:** `reference_audio` leikataan **aina** saman soittimen/laulajan toisesta kohdasta (vähintään >10 s etäisyydeltä tai kokonaan toisesta kappaleesta), jossa on **eri melodia** kuin kohdeklipissä.
2. **Modaalisuus-dropout (Input 1):**
   - ~40 %: molemmat (`reference_audio` + `caption`)
   - ~30 %: pelkkä `caption` (`reference_audio` = hiljaisuus) → malli toimii myöhemmin myös pelkällä tekstipromptilla
   - ~30 %: pelkkä `reference_audio` (neutraali yleinen `caption`, esim. `"solo instrument"`) → malli oppii seuraamaan pelkkää äänireferenssiä silloinkin kun soundia on vaikea kuvailla sanoin
3. **100 % puhtaita soolostemmejä:** Yhtään täyttä miksausta ei päästetä kohdeaudioon (`target_latents`). Lisäksi käytetään omaa yksiselitteistä ohjetekstiä:
   ```text
   Perform ONLY the single target instrument or voice following the exact pitch and timing of the control guide:
   ```

### 2.2 Neutraali Guide Synth (`guide_synth.py`)
Sama deterministinen Python-syntetisaattori renderöi ohjausäänen **sekä treenidatassa että paikallisessa `daw-core`-inferenssissä**:
- **Muoto:** 48 kHz stereo (identtinen L/R), 100 % deterministinen, nolla kaikua, nolla efektejä.
- **Aaltomuoto:** Pehmeä harmoninen aalto (`1.0*sin(f) + 0.40*sin(2f) + 0.18*sin(3f) + 0.08*sin(4f)`), koska Oobleck VAE koodaa harmonisen signaalin selvästi tarkemmin kuin puhtaan siniaallon.
- **Aluke ja dynamiikka:** Terävä 5 ms nousuramppi ja 10 ms laskuramppi, jotta nuottien alut (onsets) näkyvät selvästi 25 Hz:n latenttiavaruudessa; MIDI-velocity (tai RMS-verhokäyrä) skaalaa amplitudin.
- **Kaksi syöttötapaa samaan ohjausääneen:**
  - *MIDI / Piano Roll*: suoraan `NoteEvent`-listasta (tukee sekä yksiäänistä melodiaa että moniäänisiä sointuja).
  - *F0 + RMS (ihmisen hyräily / laululuonnos)*: irrotetaan jatkuva sävelkorkeus (`F0`) ja amplitudiverhokäyrä (`RMS`) ja resyntetisoidaan samaan harmoniseen aaltoon (säilyttää vibraton ja liu'ut, mutta poistaa alkuperäisen äänen sointivärin kokonaan!).

---

## 3. Suunniteltu hakemistorakenne (`src/daw_instrument/`)

```text
src/daw_instrument/
├── DESIGN.md              # Tämä suunnitelma (Vaiheet 0 ja 1)
├── __init__.py
├── guide_synth.py         # Deterministinen MIDI / F0+RMS -> 48 kHz neutraali ohjausaudio
├── dataset.py             # Dataparien rakennus (disjoint reference + dropout) & .pt-esilaskenta
├── modal_train.py         # Modal.com GPU-skripti (Volume, esilaskenta, LoRA-treeni, näytteet)
├── eval.py                # F0-tarkkuusmittaus + A/B-korvatestiruudukko (sama MIDI x eri soittimet)
└── adapter.py             # Paikallinen SuperInstrumentAdapter (daw-core + Intel Arc XPU + LoRA)
```

---

## 4. Vaihe 0 — Nopea PoC: "Todista erottelu korvilla"

**Budjettiarvio:** ~2–5 € Modal.comissa (`A100-40GB`, yhteensä ~30–60 min GPU-aikaa).  
**Tavoite:** Todistaa pienellä, puhtaalla ja nopealla datasetillä, että ACE-Step 1.5 oppii erottamaan **Input 1 (timbre)** ja **Input 2 (tarkat nuotit)** — ennen isompaa dataputkea ja rahankäyttöä.

### 4.1 Data (Vaihe 0)
- **URMP-datasetti** (~1 Gt, julkinen):
  - 44 kamarimusiikkiteosta, ~100 puhdasta yksittäissoittimen sooloraitaa: **viulu, alttoviulu, sello, kontrabasso, huilu, oboe, klarinetti, fagotti, saksofoni, trumpetti, käyrätorvi, pasuuna, tuuba**.
  - Jokaiselle raidalle löytyy tarkasti aikakohdistettu **MIDI** + puhdas **WAV-sooloaudio**.
- **Paloittelu ja jako:**
  - 90 % treeniin / 10 % validointiin **kappaleittain** (ei samaa kappaletta molemmissa).
  - Leikataan 12–20 s liukuviksi ikkunoiksi (~400–600 treeniparia).
  - Jokaiselle ikkunalle poimitaan `reference_audio` (6–10 s) saman soittimen eri kohdasta tai eri teoksesta.

### 4.2 Koulutusputki Modal.comissa (`modal_train.py`)
1. **Modal Volume (`daw-instrument-vol`):** Tallentaa kerran ladatun `acestep-v15-base`:n, URMP-raadat, esilasketut `.pt`-tensorit, LoRA-checkpointit ja kuuntelunäytteet — uudelleenajot eivät maksa latauksista tai esilaskennasta.
2. **Esilaskenta (1 ajo, ~5–10 min A100):**
   - Syntetisoi `guide_audio` (`guide_synth.py`).
   - Ajaa Oobleck VAE:n → `target_latents [T, 64]` ja `src_latents [T, 64]` → `context_latents = concat(src_latents, ones) [T, 65]`.
   - Ajaa ACE-Step condition encoderin (`caption` + `lyrics="[Instrumental]"` + `reference_audio`) → `encoder_hidden_states [L, D]`.
   - Tallentaa `.pt`-tiedostot + `manifest.json` Volumelle.
3. **LoRA-treeni (~20–40 min A100-40GB):**
   - Pohjamalli: `acestep-v15-base` (2B DiT, jäädytetty, `bf16`).
   - LoRA: `r=16`, `alpha=32`, `dropout=0.05`, `target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]`.
   - Flow-matching loss (`t` logit-normal / ACE-Step default), `AdamW`, `lr=1e-4`, cosine decay, gradient accumulation 4, `cfg_ratio=0.15`.
   - **Automaattiset korvatestinäytteet** epokeissa `0` (baseline), `10`, `25`, `50`: sama näkemätön testi-MIDI renderöitynä `viulu`-, `trumpetti`-, `sello`- ja `klarinetti`-referensseillä.

### 4.3 Go / No-Go -hyväksymiskriteerit (ennen Vaihetta 1)
Ladataan koulutettu ~40–80 Mt `.lora`-tiedosto paikalliselle Intel Arc XPU:lle ja arvioidaan **korvilla**:
1. **Nuottiuskollisuus:** Täysin uusi 8 tahdin MIDI-melodia soi samoilla nuoteilla ja samassa rytmissä (korkea F0-korrelaatio ohjausäänen kanssa).
2. **Puhdas soolo:** Ei ylimääräisiä rumpuja, taustasointuja tai hälyä.
3. **Timbren vaihto:** Samalla MIDI-syötteellä Input 1:n vaihto (`viulu ↔ trumpetti ↔ sello ↔ klarinetti`) muuttaa soittimen uskottavasti ja ilmeikkäästi.
4. **Ei katastrofaalista unohtamista:** Testataan LoRAn kanssa (`scale=0.5..1.0`) että perusmallin suomenkielinen laulutaito säilyy ehjänä.

*(Jos Vaihe 0 epäonnistuu nuottitarkkuudessa VAE-ohjausäänen kautta, tehdään ennen Vaihetta 1 välikokeilu kevyellä suoraan 25 Hz piano-rollista `context_latents`:iin projisoivalla adapterikerroksella.)*

---

## 5. Vaihe 1 — Täysi Super-Instrumentti & `daw-web`-integraatio

**Budjettiarvio:** ~15–35 € Modal.comissa (`H100` tai `A100-80GB`, ~4–10 h GPU-aikaa).  
**Edellytys:** Vaiheen 0 korvatesti läpäisty.

### 5.1 Laajennettu monisoitin- ja lauludata
Kaikki lähteet muunnetaan täsmälleen samaan `(Guide Audio, Disjoint Timbre Ref + Caption, Lyrics) → Solo Stem` -formaattiin:
1. **Orkesterisoittimet:** **URMP** (jouset, puupuhaltimet, vaskipuhaltimet).
2. **Bändi- ja elektroniset soittimet:** **Slakh2100** (sähkökitarat, akustiset kitarat, sähkö- ja synabassot, pianot, sähköpianot, syntikat, urut — valitaan puhtaat, aktiiviset ikkunat ilman hiljaisia osuuksia).
3. **Ilmeikäs kitara:** **GuitarSet** (tarkka MIDI/F0 + akustinen kitara).
4. **Laulu (MIDI/F0 + sanat + puhdas soololaulu):**
   - Avoimet monikieliset lauludatasetit (**GTSinger** / **OpenSinger** / **M4Singer** / **VocalSet**), joissa jokaisella raidalla on tarkka F0/nuottitaso + sanat + puhdas vokaaliraita.
   - **Suomi-ankkuri (suositeltava):** 10–30 minuuttia puhdasta suomenkielistä soololaulua (esim. omia äänityksiä tai puhtaita vapaasti lisensoituja acapella-pätkiä + niistä irrotettu F0+RMS-ohjaus + oikeat sanat). Riittää lukitsemaan suomen prosodian ja ääntämyksen LoRA-reititykseen.

### 5.2 Koulutus (Vaihe 1)
- **Malli & kapasiteetti:**
  - Ensisijaisesti `acestep-v15-base` (2B) + LoRA `r=32`, `alpha=64` (tai `LoKr` jos tarvitaan enemmän kapasiteettia laajalle soitinkirjolle).
  - Valinnainen jatkoaskel: sama putki **4B `acestep-v15-xl-base`**:lle, jos 2B:n äänenlaatu jää rajoitteeksi (mahtuu paikalliselle 28 Gt Arcille sellaisenaan).
  - **Modulaarisuusoptio:** Jos yhteinen LoRA kompromissaa laulun ja instrumenttien välillä, voidaan kouluttaa kaksi erillistä ~80 Mt LoRAa (`instruments.lora` ja `vocals.lora`), joita `AceStepHandler` vaihtaa lennossa sekunnissa!
- **Tasapainotettu näytteenotto:** Soitinperheet (jouset, puhaltimet, kitarat, koskettimet, basso, synat, laulu) painotetaan tasapainoon, ettei Slakh2100:n piano/basso jyrää harvinaisempia puhaltimia ja laulua.

### 5.3 Kolme soittotapaa paikallisessa DAW:ssa (`daw-core` + `daw-web`)
1. **Piano Roll → mikä tahansa soitin:** Piirrä/tuo nuotit → valitse raidan **Timbre Reference** (5 s ääninäyte tai tekstiprompti) → klikkaa **Render**.
2. **Piano Roll + sanat → laulaja:** Piirrä melodia + kirjoita suomenkieliset (tai minkä tahansa kielen) sanat → valitse lauluäänireferenssi/kuvaus → **Render**.
3. **Hyräily / oma luonnos → super-instrumentti:** Pudota oma hyräilty/laulettu/soitettu audio raidalta → `guide_synth.py` irrottaa `F0 + RMS` -ohjausäänen → vaihda timbre viuluksi, torveksi tai toiseksi laulajaksi säilyttäen oman ajoituksen ja vibraaton 100 %!

### 5.4 Integraatio `daw`-ekosysteemiin
- **`SuperInstrumentAdapter`** (`src/daw_instrument/adapter.py` + rekisteröinti `daw_adapters`:iin):
  - Toteuttaa olemassa olevan `GeneratorAdapter`-rajapinnan (`daw-core/protocols.py`).
  - Lukee raidan `NoteEvent` + `LyricEvent` + `TrackIdentity` (`audio_anchor` = `reference_audio`, `prompt` = `caption`) → syntetisoi `guide_audio` → ajaa paikallisen `acestep-v15-base` + `super_instrument.lora` Intel Arc XPU:lla (~12–20 s / 16 tahdin raita).
  - Kunnioittaa kaikkia olemassa olevia `daw-core`-takuita: **pinnatut tahdit pysyvät bitintarkkoina**, ei vuotoa muihin raitoihin, täysi `Take`- ja `Undo/Redo`-historia.
- **`daw-web` UI:**
  - Raidan asetuksiin `Timbre Ref` -pudotusalue (5 s WAV/FLAC/MP3) + `Super-Instrument` renderer-valinta, jonka jälkeen olemassa oleva **Piano Roll + Render** tuottaa suoraan ilmeikkään neuroverkkostemmin!

---

## 6. Riskit ja varasuunnitelmat

| Riski | Todennäköisyys | Varasuunnitelma |
|---|---|---|
| Oobleck VAE pehmentää nuottirajoja tai polyfoniaa ohjausäänessä | Keskitaso | Rikkaampi transientti-aluke Guide Synthissä; jos ei riitä, pieni opetettava 25 Hz piano-roll → 64-d projektioadapteri suoraan `context_latents`:iin |
| Malli vuotaa taustasointuja/rumpuja soolostemmiin | Matala (kun treenidata 100 % sooloa) | Tiukempi suodatus treenidatasta + negatiivinen/selkeä `# Instruction` + CFG-skaalaus (`guidance_scale=5..7`) |
| Suomen ääntämys heikkenee monisoitin-LoRAn alla | Keskitaso | Pieni suomi-ankkuridata Vaiheessa 1 ja/tai erilliset `instruments.lora` + `vocals.lora` |
| Modal-treenin kustannusten karkaaminen | Matala | Aina esilasketut `.pt`-tensorit `modal.Volume`:lle + Vaiheen 0 Go/No-Go -korvatesti (~2–5 €) ennen Vaihetta 1 |

---

## 7. Toteutusjärjestys (kun päätetään aloittaa)

1. `src/daw_instrument/guide_synth.py` + yksikkötestit (deterministisyys, tarkka pituus, F0-tarkkuus).
2. `src/daw_instrument/dataset.py` (URMP-lataus, disjoint reference -paritus, `.pt`-esilaskenta ACE-Step 1.5 -muotoon).
3. `src/daw_instrument/modal_train.py` (Modal Volume + esilaskenta + LoRA-treeni + automaattiset korvatestinäytteet).
4. **Vaiheen 0 ajo Modalissa & paikallinen korvatesti Arcilla** (`eval.py`). ✅
5. Jos Go → Vaihe 1 (GTSinger + GuitarSet + URMP → `loras/stage1_super` → `SuperInstrumentAdapter` + `daw-web`). ✅

---

## 8. Vaihe 2 — Bändi-, kosketin-, basso- ja synasoittimet + Polyfonia (`stage2_super`)

**Tavoite:** Laajentaa Vaihe 1:n orkesteri + laulu + akustinen kitara -super-instrumentti kattamaan täysi bändi- ja elektroninen soitinpaletti sekä moniääniset soinnut (polyfonia) säilyttäen Vaihe 1:n huipputarkkuuden (viulu 98.7 %, akustinen kitara 98.7 %, zero-shot suomi-laulu 70.9 %).

### 8.1 Data ja esikäsittely (Slakh2100-redux)
- **Lähde:** Virallinen `slakh2100_flac_redux.tar.gz` (Zenodo `4599666`), striimattuna suoraan Modal Volumelle (`setup_stage2`), ohittaen `omitted/`, `mix.flac`, `all_src.mid` ja rumputrackit (`is_drum: true`).
- **Soitinluokat (`SLAKH_INSTRUMENTS`):** `piano_ac`, `epiano` (Rhodes/Wurlitzer), `organ` (Hammond), `gtr_ac`, `gtr_el_clean`, `gtr_el_dist`, `bass_el`, `bass_synth`, `synth_lead`, `synth_pad`, `strings_ens`, `brass_ens`.
- **CC 64 Sustain-pedaali:** `parse_midi_file` käsittelee sustain-pedaalin (`CC 64 >= 64`), jotta pianon ja sähköpianon soivat soinnut vastaavat tarkasti FLAC-kohdeäänen sointia.
- **Polyfonia-tietoinen ikkunavalinta (`build_slakh_balanced_pairs`):** Jokaisesta ikkunasta mitataan moniäänisyys (`measure_polyphony`) ja säilytetään ~55 % sointu-/polyfonisia ikkunoita sekä ~45 % melodisia/arpeggio-ikkunoita, kappaletasolla hajautettuna (`max_pairs_per_class=320`).
- **Sharded tensor cache (`cache_manifest.json`):** Stage 2 linkittää suoraan olemassa olevan 10.9 Gt `tensors/stage1_super/packed_cache.pt` -tiedoston ja laskee vain uudet Slakh2100-tensorit (`slakh_packed_cache.pt`).

### 8.2 Tasapainotettu näytteenotto & koulutus
- **Hierarkkinen perhetasapainotus (`build_balanced_epoch_indices`, `balance_strength=0.75`):** Tasapainottaa jokaisessa epokissa ensin soitinperheet (`strings_solo`, `strings_ens`, `woodwinds`, `brass`, `vocals`, `guitar_ac`, `guitar_el`, `bass`, `keys`, `synth`) ja perheen sisällä alisoittimet (esim. `gtr_el_dist` vs `gtr_el_clean`, `organ` vs `piano_ac`, `bass_synth` vs `bass_el`) matalavarianssisella stratifioidulla kierrolla.
- **LoRA-kapasiteetti:** `r=48`, `alpha=96` (~128 Mt, `q_proj/k_proj/v_proj/o_proj`), `epoch_samples=4800`, 20 epokkia A100-40GB:lla.
- **Moniääninen + yksiääninen arviointi:** Automaattiset korvatestit 5 epokin välein:
  - Yksiääniset + basso (`within_1_semitone` + `chroma_cosine`): `vn`, `voc_fi`, `gtr_el_dist`, `bass_el` (`fmin=35 Hz`), `synth_lead`.
  - Polyfoniset 4-ääniset soinnut (`measure_chroma_fidelity`): `piano_ac_poly`, `epiano_poly`, `synth_pad_poly`.

### 8.3 Ajo-ohje (Modal)
```bash
# 1. Striimaa ~240 puhdasta Slakh2100-kappaletta Modal Volumelle (CPU-only)
.venv/bin/modal run src/daw_instrument/modal_train.py --stage setup_stage2

# 2. Esilaske Slakh2100-tensorit (A100-40GB, linkittää Stage 1 -cachen suoraan)
.venv/bin/modal run src/daw_instrument/modal_train.py --stage preprocess_stage2

# 3. Kouluta tasapainotettu Stage 2 LoRA (r=48, a=96, 20 epokkia, 4800 näytettä/epokki)
.venv/bin/modal run src/daw_instrument/modal_train.py --stage train --run-name stage2_super --rank 48 --alpha 96 --epochs 20 --epoch-samples 4800

# 4. Lataa LoRA ja korvatestinäytteet paikalliselle Intel Arc XPU:lle
.venv/bin/modal volume get daw-instrument-vol runs/stage2_super/final/adapter ./loras/stage2_super
.venv/bin/modal volume get daw-instrument-vol runs/stage2_super/eval_audio ./loras/stage2_eval_audio
```

---

## 9. Vaihe 2 XL (`stage2_xl_super`, 4B) & Ankkurointi (Long-Pass + Prefix-Inpaint)

- **4B XL -malli (`acestep-v15-xl-base`, 256 LoRA-kohdetta, `r=48, a=96`):** Koulutettu Modal H100:lla (20 epokkia, `train_loss=0.3981`, `val_loss=0.4204`, vs. 2B `0.428 / 0.453`). Oobleck VAE -latentit ja `silence_latent.pt` ovat bitti-identtisiä 2B:n kanssa; vain `encoder_hidden_states` esilaskettiin 4B XL -enkooderilla (`xl_enc_cache.pt`).
- **4B XL -inferenssiasetukset (`adapter.py` / `super_instrument_worker.py`):**
  - `shift=3.0` automaattisesti `xl`-malleille (virallinen XL-aikataulu).
  - `lora_scale=0.85` oletuksena 4B XL -lauluraidoilla (säilyttää puhtaamman natiivin suomen kielen ääntämyksen pitäen samalla melodian 87–92 % tarkkuudessa) ja `1.0` soittimilla.
  - `guidance_scale=2.5` oletuksena, kun `reference_audio` tai `prefix_inpaint` on aktiivinen.
- **Ankkurointiratkaisu (miksei pelkkä `reference_audio` riitä):**
  - `reference_audio` kulkee karkean Timbre Encoderin läpi (joka toistaa klipin 30 s:ksi ja poimii satunnaisia siivuja), joten irralliset 8 tahdin klipit vaeltavat syntikkapatchin ja tilan osalta.
  - **Pitkä yhden ajon renderöinti (32 tahtia ≈ 74 s):** LoRA:n paikallinen `context_latents`-ohjaus yleistyy 16 s treeni-ikkunasta 74 sekuntiin (`< 1,1c` bassovirhe, `94–96 %` pad-sointutarkkuus) ilman yhtään saumaa.
  - **Prefix-Inpaint-jatkaminen (`task_type="lego"`, `repainting_start = prefix_sec`):** `SuperInstrumentAdapter` liittää nyt automaattisesti raidan edeltävän `context_audio["pre_roll"]`-audion (`<= 5 s`, häviöttömät Oobleck-VAE-latentit, `chunk_mask=0`) ohjausäänen eteen ja leikkaa sen siististi pois tuloksesta (`super_instrument_worker.py`), lukiten tarkan syntikkapatchin, EQ:n ja huonekaiun osiorajojen yli. Opt-out: `params={"prefix_inpaint": False}`.
