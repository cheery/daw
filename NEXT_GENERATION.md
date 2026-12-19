# Super-Instrument 2.0 — Mitä opimme ja minne mennään seuraavaksi

> **Päiväys:** 2026-12-19  
> **Tausta:** Ensimmäisen albumin (*Kaikukone — Autonominen Kaaos*, 9 raitaa, julkaistu YouTubessa) ja **Stage 5 Dual-LoRA** -suomivokaalimallin valmistumisen jälkeinen arkkitehtuurikoonti. Suunnitelma jatkuu, kun Modal.com-budjetti uudistuu (~1 kk päästä) — kaikki valmis data säilyy tallessa Modal-voluumissa `daw-instrument-vol`.

---

## 1. Mitä olemme oppineet (Stage 0 → Stage 5 + ensimmäinen albumi)

1. **Symbolinen partituuri + erilliset neuro-raidat toimii yllättävän hyvin.**
   - Yhteinen MIDI-nuottidata, sointukierto ja tempo sitovat itsenäisesti renderöidyt raidat (piano, basso, jouset, cembalo, kitarat, laulut) koherentiksi kokonaisuudeksi ilman, että koko miksaus suttaantuu yhdeksi muokkaamattomaksi massaksi.
   - Jokaisen raidan saa miksattua, paikattua ja vaihdettua erikseen, ja käyttäjän omat ideat (kuten `projects/piano.daw` → *Hiljainen huone*) pystyy jalostamaan täysimittaiseksi julkaisuksi.

2. **ACE-Step 4B XL on "ylisuuri" yksittäisten kuivien raitojen renderöintiin.**
   - Käytämme 4 miljardin parametrin *koko kappaleen* diffuusiomallia renderöimään yhtä kuivaa instrumentti- tai lauluraitaa kerrallaan. Suuri osa mallin kapasiteetista on bändisovitusta ja miksausta, jota yritämme aktiivisesti tukahduttaa prompteilla (`solo ... single instrument only, no instruments`).
   - Käytännössä huomasimme jo, että **2B Turbo (8 askelta)** riitti instrumenttiraidoille erinomaisesti (~10 s / 54 s klippi Intel Arc XPU:lla), kun taas 4B XL tarvittiin oikeastaan *vain laulua varten*.
   - *(Huomio verrokeista: esimerkiksi **YuE** ei ole kevyempi — se on kaksivaiheinen 7B + 1B autoregressiivinen LLM, eli muistin ja nopeuden puolesta vielä raskaampi kuin ACE-Step 2B/4B. Aidosti kevyt sukupolvi syntyy eriyttämällä tehtävät pienempiin erikoismalleihin.)*

3. **Laulun suurin pullonkaula ei ole äänenlaatu, vaan teksti–nuotti-kohdistus ja foneettinen kytkentä.**
   - **Stage 5 Dual-LoRA** (`lyric_encoder_lora` + `decoder` LoRA) pudotti suomenkielisen laulun Whisper-CER:n tasolta **70,9 % → 2,53 %** (keskiarvo 62,8 % → 4,43 %), kun poistimme 16 kHz FLEURS-datan ja koulutimme 22–48 kHz suomipuheella + 48 kHz GTSinger-laululla.
   - Silti `projects/piano.daw` -kokeilu osoitti diffuusiopohjaisen tekstiehdollistuksen perusrajoitteen:
     - Malli päättelee edelleen *implisiittisesti*, mikä tavu osuu millekin nuotille.
     - Jos nuotteja on liian vähän suhteessa tavuihin (esim. 16 pitkää nuottia vs. 28 tavua), malli alkaa änkyttää tai niellä tavuja.
     - `[Verse]`-tagi vetää helposti puhelauluun (koska 50 % suomipuhedatasta käytti `[Verse]`-tagia), kun taas `[Chorus]` laulaa puhtaammin.
     - Väärä sävellajimetadata (esim. `C` kun melodia on `C#`) ja edellisen huonon oton (`previous_take`) mukaanotto kontekstiin heikentävät tulosta.

4. **Puuttuva musiikillinen palanen: raitojen välinen mikro-vuorovaikutus.**
   - Nykyisellään soittimet eivät "kuule" toisiaan kuin yhteisen nuottiruudukon kautta. Basso ei vielä reagoi pianon mikroajoitukseen tai laulajan hengitykseen ja dynamiikkaan.

---

## 2. Seuraavan sukupolven arkkitehtuuri (Super-Instrument 2.0)

Sen sijaan että yksi 4B yleismalli yrittää tehdä kaiken, **Super-Instrument 2.0** jakaa työn 2–3 erikoistuneeseen, **10–50× kevyempään** malliin, jotka kytkeytyvät suoraan nykyiseen `daw_core`-adapterirajapintaan:

### A. Laulu: Dedikoitu suomenkielinen SVS + SVC (~50–150 M parametria)
Tämä on ylivoimaisesti suurin laatu-, nopeus- ja käytettävyysloikka:

1. **SVS (Singing Voice Synthesis — esim. DiffSinger / Flow-Matching SVS, ~40–100 M):**
   - **Syöte:** eksplisiittinen foneemijono + tavuajoitus + tarkka nuotti-/F0-käyrä + energia/dynamiikka.
   - **Miksi suomi on unelmakieli tähän:** suomessa teksti → foneemit (G2P) on käytännössä ~99 % säännönmukainen (lyhyet vs. pitkät vokaalit ja geminaatat näkyvät suoraan kirjoitusasusta!).
   - **Hyödyt:**
     - **Lähes 100 % deterministinen ääntäminen:** ei enää änkytystä, tavujen nielemistä, hallusinoituja sanoja tai `[Chorus]`-kikkoja.
     - **Tarkka nuottikontrolli:** vaikka käyttäjä piirtää vain 16 nuottia, DAW:n suomi-tavuttaja voi jakaa tavut siististi tai näyttää suoraan nuotti–tavu-kohdistuksen piano rollissa.
     - **Nopeus:** **0,5–2 sekuntia per klippi** (jopa ilman raskasta GPU:ta — lähes reaaliaikainen DAW-työnkulku!).

2. **SVC (Singing Voice Conversion / Zero-Shot Timbre Transfer — esim. Seed-VC / Flow-SVC, ~50–150 M):**
   - Ottaa SVS:n tuottaman täysin tarkan, foneettisesti puhtaan suomilaulun ja vaihtaa siihen lennossa halutun äänenvärin/persoonan yhdestä 5–10 s referenssiklipistä (intiimi indie-mies, oopperasopraano, sub-basso, industrial rock, jne.).
   - Ratkaisee samalla **äänen yhtenäisyyden** koko kappaleen ja albumin yli (sama "Kaikukone"-laulaja säkeistöstä kertosäkeeseen ilman sävyn vaihtelua!).

> **Bonus — miten kouluttaa SVS/SVC suomelle ilman suurta suomenkielistä lauludataa?**  
> Käyttämällä **jo olemassa olevaa Modal-dataamme** (6 920 klippiä 22–48 kHz suomipuhetta + 48 kHz GTSinger-laulua) **monikielisellä IPA-foneemistolla**:
> - GTSinger opettaa laulun akustiikan (pitkät vokaalit, vibrato, korkeat/matalat rekisterit, dynamiikka, hengitys).
> - 22–48 kHz suomipuhe (`finnish_vocal_hq`) opettaa suomen IPA-foneemit (`æ/ä`, `ø/ö`, `y`, vokaalien ja konsonanttien pituusoppositiot, r-rullaus).
> - Lisäksi **Stage 5 Dual-LoRA:lla voi tarvittaessa generoida synteettistä 48 kHz suomenkielistä acapella-lauludataa (distillation!)**, suodattaa parhaat klipsit Whisper-CER < 2 % + pitch-fidelity > 0.90 -seulalla ja opettaa ne suoraan kevyeen ~80M SVS-malliin!

### B. Instrumentit: Kevyt MIDI-to-Audio / Flow-Matching Stem Synth (~150–500 M)
- Nykyisen 2B/4B yleismallin tilalle (tai rinnalle):
  - **Vaihtoehto 1 — Pieni dedikoitu stem-malli (300–500 M, 4-step distilled flow matching):** koulutettu *vain* `MIDI + velocity + soitinprompti → kuiva yksittäinen soitinraita` (URMP + GuitarSet + Slakh2100/syntetisoidut stemit). Nopea (~1–2 s / 30 s) ja 10× kevyempi VRAM-jalanjälki.
  - **Vaihtoehto 2 — Hybridi DDSP / fyysinen mallinnus + kevyt neuro-timbre-reamp (~30–100 M):** kevyt syntetisaattori tai SoundFont tuottaa tarkan ajoituksen, artikulaation ja dynamiikan; pieni neuro-timbremalli muuntaa äänen realistiseksi huopapianoksi, sähköbassoksi, jousiksi tai cembaloksi.

### C. Kevyt konteksti-sitominen raitojen välille
- Lisätään pieneen stem-malliin valinnainen **kevyt konteksti-enkooderi** (esim. matalaresoluutioinen rytmi-/harmonia-embedding muiden raitojen miksauksesta, StemGen / Diff-A-Riff -hengessä).
- Näin basso voi elää pianon mikroajoituksen mukana ja laulu reagoida rumpujen dynamiikkaan ilman, että muut soittimet vuotavat raitaan.

---

## 3. Vertailu: Nykyinen vs. Super-Instrument 2.0

| Ominaisuus | Nykyinen (ACE-Step 1.5 XL + Turbo) | Super-Instrument 2.0 (Eriytetty) |
|---|---|---|
| **Laulumallin koko** | 4B parametria (DiT + Dual-LoRA) | ~50–100M SVS + ~50–150M SVC |
| **Soitinmallin koko** | 2B Turbo (8 askelta) | ~150–400M Stem-Flow / Neural Re-Amp |
| **Renderöintiaika / klippi** | 12–25 s (Arc XPU) | ~0,5–2 s (lähes reaaliaikainen!) |
| **VRAM-tarve** | ~16–20 GB | ~1–4 GB (pyörii kevyesti samanaikaisesti!) |
| **Suomen ääntämisen varmuus** | Korkea Stage 5:llä, herkkä nuottitiheydelle | Lähes 100 % deterministinen (IPA + F0) |
| **Web-UI:n käytettävyys** | Vaatii `[Chorus]`-tagin & tarkan nuottitiheyden | Kirjoitat sanat + nuotit → toimii ekalla |

---

## 4. Mitä meillä on jo tallessa (valmiina kuukauden päästä!)

### Modal.com persistent volume: `daw-instrument-vol` (`/vol`)
- **`/vol/finnish_vocal_hq/`** — 6 920 laadulla suodatettua 22–48 kHz suomenkielistä puheklippiä (`manifest.jsonl`, Common Voice 22.0 + EuroSpeech-24kHz + CSS10, 0 % 16 kHz FLEURS-kuraa).
- **`/vol/gtsinger/`** — 48 kHz studiolauludata (monikielinen puhdas acapella + tarkat MIDI/nuottiajoitukset!).
- **`/vol/urmp/` & `/vol/guitarset/`** — yksittäiset akustiset soitinraidat + tarkat nuotti/F0-annotaatiot.
- **`/vol/runs/stage5_fi_vocal_xl/`** — koulutettu Stage 5 Dual-LoRA + esilasketut datat.

### Paikallisesti `/home/henri/daw/`
- **`loras/stage5_fi_vocal_xl/`** — valmis Stage 5 Dual-LoRA (sekä `adapter_model.safetensors` että `lyric_encoder_lora/`).
- **`loras/stage2_turbo_super/`** — nopea 2B Turbo -instrumentti-LoRA.
- **`src/daw_core/` & `src/daw_web/`** — valmis DAW-ytimen tietomalli, adapterirajapinta ja selainkäyttöliittymä.

---

## 5. Konkreettinen toimintasuunnitelma (kun Modal-budjetti aukeaa ~1 kk päästä)

### Vaihe 0 — Ilmaiset paikalliset parannukset (voi tehdä jo ennen Modal-koulutusta!)
- [ ] **Web-UI:n vokaalioletusten korjaus** (`src/daw_web/` & `src/daw_instrument/adapter.py`):
  - Käytä automaattisesti `[Chorus]`-tagia lauluraidoilla (ellei käyttäjä valitse `[Spoken Word]`).
  - Laske oletussävellaji MIDI-nuoteista (ettei `C` jää päälle `C#`-melodiaan).
  - Lisää **suomenkielinen automaattitavuttaja**, joka varoittaa jos nuotteja on liian vähän suhteessa tavuihin — tai jakaa pitkät nuotit haluttaessa automaattisesti tavuille.
  - Älä syötä `previous_take`-kontekstia laulun uudelleenrenderöintiin oletuksena.
  - Nostetaan oletusaskeleet `24 → 32`, `use_adg=True`, `decoder_scale=0.82`, `lyric_lora_scale=1.0`.
- [ ] **Kokeile valmiita kevyitä SVC-malleja paikallisesti** (esim. Seed-VC) olemassa olevien Stage 5 -vokaalien päälle äänen yhtenäisyyden ja tyylinvaihdon testaamiseksi.

### Vaihe 1 — Kevyen suomenkielisen SVS-prototyypin data & koulutus (Modal, arvio ~$10–25)
- [ ] Rakenna **suomen IPA-foneemimuunnin (G2P)** + MFA / forced aligner Modal-voluumin `/vol/finnish_vocal_hq/` -datalle (6 920 klippiä → tarkat foneemiajoitukset + F0-käyrät).
- [ ] *(Valinnainen tehoboosti)* Generoi Stage 5 Dual-LoRA:lla 500–1 500 puhdasta 48 kHz suomenkielistä laulupätkää (eri tempot, asteikot, vokaalipituudet), suodata automaattisesti Whisper-CER < 2 % & pitch-fidelity > 0.90 → **synteettinen suomi-lauludatasetti** (`distillation`)!
- [ ] Kouluta kevyt **~50–100M Flow-Matching SVS -malli** (DiffSinger / Variance+Acoustic -arkkitehtuuri, 48 kHz vocoder kuten NSF-HiFiGAN / BigVGAN-v2) yhdistetyllä `GTSinger (48 kHz) + finnish_vocal_hq (22–48 kHz) + distilled FI singing` -datalla.
  - A100-40GB / H100: pieni ~80M malli kouluttuu nopeasti (~1–2 h ≈ murto-osa 4B XL -mallin kustannuksesta!).

### Vaihe 2 — SVS + SVC -adapteri osaksi DAW:ta
- [ ] Lisää uusi kevyt adapteri `src/daw_instrument/svs_adapter.py` (`super_vocal_v2`):
  - Teksti → suomi-tavutus & IPA → nuottikohdistus → SVS (0,5–2 s) → valinnainen SVC-timbren vaihto.
  - Testaa suoraan `projects/piano.daw`:lla ja vertaa käyttökokemusta + äänenlaatua Stage 5 XL:ään!

### Vaihe 3 — Kevyt soitinmoottori (Super-Instrument 2.0 Audio)
- [ ] Evaluoi kevyt (~300M) flow-matching-soitinmalli tai DDSP + neural-reamp -hybridi URMP + GuitarSet -datalla, jotta koko DAW (soittimet + laulut) pyörii sekunneissa ja mahtuu kerralla muistiin ilman mallien lataus-/poistotaukoja!

---

## 6. Muistilista kuukauden päähän (aloituskomento)

Kun palaat asiaan kuukauden päästä:
1. Varmista että Modal-voluumin data on tallessa:
   ```bash
   modal volume ls daw-instrument-vol
   modal volume ls daw-instrument-vol finnish_vocal_hq
   ```
2. Päätä aloitetaanko:
   - **Polku 1 (nopein voitto):** Stage 5 -distillaatio + kevyt ~80M suomenkielinen SVS-laulumalli.
   - **Polku 2 (käytettävyys heti):** Web-UI:n suomi-tavuttaja & vokaalioletukset kuntoon ennen uutta koulutusta.
   - **Polku 3 (koko 2.0):** SVS + SVC -laulu + kevyt soitinmoottori.
