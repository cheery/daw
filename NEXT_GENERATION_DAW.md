# NEXT GENERATION DAW — Opit DAW 1.0:sta ja kohti Provenance-First -musiikkityökalua

> **Päiväys:** 2026-12-19  
> **Liittyy myös:** [NEXT_GENERATION.md](NEXT_GENERATION.md) (Super-Instrument 2.0 -äänimoottori)  
> **Status:** Elävä muistiinpano- ja suunnitteludokumentti — kerätään oikeita käyttökokemuksia nykyisestä DAW:sta ja tislataan niistä seuraava sukupolvi.

---

## 1. Rehellinen diagnoosi: miksi DAW 1.0 tuntui epäonnistuneelta

Vaikka itse **Super-Instrument + Stage 5 Dual-LoRA** -äänimoottori tuotti kokonaisen julkaistun albumin (*Kaikukone — Autonominen Kaaos*), kaikki albumin kappaleet syntyivät lopulta Python-skripteillä suoraan `daw_core`-ytimen päälle — ei Web-DAW:n käyttöliittymällä.

Heti kun kappaletta yritettiin tehdä käsin DAW:lla (`projects/piano.daw`), vastaan tuli neljä periaatteellista ongelmaa:

### 1. Träkkilista hallitsee koko ohjelmaa väärällä metaforalla
- Perinteisen DAW:n (aikajana + iso träkkilista + klipit + taket träkissä) metafora on periytynyt 1970-luvun moniraitanauhurista ja miksauspöydästä.
- **Träkkilista ja mikseri kuuluvat kyllä asiaan**, koska lopussa äänet pitää miksata ja sovittaa yhteen aikajanalle — mutta **se ei kuuluisi olla ohjelman pääasiallinen sävellys- ja ideointinäkymä**.
- Kun **jokainen musiikillinen elementti pakotetaan olemaan "träkki" tai "take träkissä"**, luova työnkulku menee tukkoon:
  - Yhtä 8 tahdin pianomotiivia ei voi käsitellä itsenäisenä uudelleenkäytettävänä ideana (joka soi introssa, säkeistössä ja outrossa).
  - Eri laulupersoonien tai kokeilujen tekeminen (esim. *Auto on punainen* 8 hahmoa tai *Katkarapukonserton* sopraano + basso) muuttuu raskaaksi träkki- ja take-jonglööraukseksi.
  - Raitojen väliset riippuvuudet katoavat näkyvistä.

### 2. Alkuperädata (provenance) tuli mukaan liian myöhään
- DAW 1.0:ssa alkuperädata (`Provenance`, `inputs`, `params`, `deps_hash`, `stale`) rakennettiin myöhään ja jäi käyttöliittymässä vain passiiviseksi, vain luku -tilassa olevaksi tekstilokiksi (`src/daw_web/static/app.js` → `renderProvenancePanel`).
- Seuraus näkyi käytännössä heti:
  - `piano.daw`-projektissa laulun lyriikat päätyivät piiloon vain yksittäisen oton `provenance.params`-kenttään, kun itse raidan symbolisessa datassa oli `lyrics_count: 0`.
  - Kun halusimme päivittää `sunny_synthwave_starter.daw`:n vokaalit Stage 5:lle niiden alkuperätietojen pohjalta, käyttöliittymä ei osannut tehdä sitä — piti kirjoittaa Python-skripti lukemaan alkuperädata ja ajamaan resepti uudella mallilla.

### 3. Tilanhallinta ja datan katoaminen tappavat luovan virtauksen
- Konkreettinen bugi (`src/daw_web/static/app.js`, `selectTrack(trackId)`):
  - Pianorullaan klikatut nuotit elivät vain selaimen muistissa (`state.symbolic.notes`), kunnes käyttäjä muisti painaa `Save Notes`.
  - Heti kun käyttäjä klikkasi träkkipaneelia (jopa samaa raitaa!), `selectTrack()` haki symbolisen datan palvelimelta ja **ylikirjoitti tallentamattomat nuotit varoittamatta**.
- Luovan työkalun perussääntö: **käyttäjän syöttämä nuotti, sana tai idea ei saa koskaan kadota klikkaamalla väärää paneelia.**

### 4. Tekoälymallin raa'at vivut vuotavat käyttäjän syliin
- `piano.daw`-kokeilussa Web-UI jätti päälle väärän sävellajin (`C` vaikka melodia oli `C#`), väärän LoRA:n pianolle (`stage4_fi_xl` laulu-LoRA), `[Verse]`-tagin (`[Chorus]`-tagin sijaan), `previous_take`-kontekstin vanhasta huonosta otosta, eikä varoittanut nuotti–tavu-epäsuhdasta (16 pitkää nuottia vs. 28 tavua).

---

## 2. DAW 2.0:n ydinajatus — Provenance-First & Elementtikeskeinen studio

Kun mietimme, miten itse asiassa *rakensimme* kaikki albumin onnistuneimmat kappaleet, ajattelimme **motiiveina, osioina, laulufraaseina, tyyleinä ja resepteinä** — ja vasta viimeisenä vaiheena litistimme ne träkeiksi miksausta varten.

DAW 2.0 kääntää arkkitehtuurin oikein päin:

### 1. Ydinyksikkö ei ole `Track`, vaan `Element / Node` alkuperägraafissa (DAG)
Kaikki projektissa on **ensiluokkainen, automaattisesti tallentuva solmu**, jolla on eksplisiittinen alkuperä ja riippuvuudet:

- **Sointu- ja rakennekartta (`SongMap / Section`):** osiot (Intro, Säkeistö, Kertosäe, Silta, Outro), tempo ja automaattisesti nuoteista tunnistettava sävellaji.
- **Motiivi / Fraasi (`Phrase / Motif`):** nuotit + rytmi + valinnaiset tavu–nuotti-kohdistetut lyriikat. Itsenäinen objekti, ei sidottu yhteen träkkiin — samaa motiivia voi sijoittaa useaan osioon, transponoida tai antaa eri soittimille/laulajille.
- **Äänenväri / Persoona (`Voice / Instrument Profile`):** nimetty, uudelleenkäytettävä soitin- tai laulajaprofiili (prompti + malli/LoRA + timbre-ankkuri + oletusasetukset, esim. *"Huopapiano"*, *"Melodinen indie-basso"*, *"Kaikukone-tenori"*).
- **Toteutus / Renderöinti (`Realization`):** puhtaasti johdettu äänitulos reseptistä:
  ```text
  Realization = Engine(Phrase + Section/Harmony + Voice + OptionalContext + Seed)
  ```
  - Ei ole "maaginen tiedosto träkissä", vaan **elävä reseptisolmu**, joka tietää täsmälleen mistä syötteistä se tuli.
  - Jos muokkaat syötettä (esim. yhtä sanaa, yhtä nuottia tai vaihdat mallin Stage 5 → SVS 2.0), vain siitä riippuvat toteutukset merkataan vanhentuneiksi (`stale`) ja ne voi päivittää tai haarauttaa rinnakkaisversioksi yhdellä klikkauksella.

### 2. Näkymät työvaiheen mukaan (träkkilista takaisin oikeaan rooliinsa!)
Ohjelmassa on kolme selkeää linssiä samaan alkuperägraafiin:

1. **Sävellys- ja lyriikkatyöpöytä *(päänäkymä)*:**
   - Keskittyy **yhteen ideaan / fraasiin kerrallaan**: nuotit + suoraan nuotteihin sidotut tavut/lyriikat + sointupohja + valittu ääni/persoona + nopea kuuntelu & variaatioiden vertailu.
   - Ei jättimäistä träkkilistaa viemässä tilaa tai rikkomassa keskittymistä.
2. **Alkuperä- ja reseptigraafi *(Provenance Studio)*:**
   - Näet selkeästi mistä jokainen elementti on syntynyt (`piano.daw-motiivi → pianoraita + basson sointupohja + laulun melodia`).
   - Voit kopioida reseptejä, haarauttaa kokeiluja (A/B), palata mihin tahansa aiempaan versioon tai päivittää koko kappaleen kerralla uudelle äänimoottorille.
3. **Sovitus & Mikseri *(Arrangement & Mix View)*:**
   - Täällä **träkkilista / mikseri** on juuri omassa luontevassa roolissaan: elementtien sijoittelu osioihin, tasot (`gain`), panorointi (`pan`), tilavaikutelma, LUFS-tavoite ja valmiin kappaleen/albumin vienti.

### 3. Tilanhallinnan perusperiaatteet (ei koskaan enää kadotettuja nuotteja)
- **Automaattinen, välitön tallennus + rajaton Undo/Redo** (event-sourcing / kevyt snapshot-historia): ei erillistä `Save Notes` -nappia, joka unohtuu.
- **Yksi totuudenlähde:** UI ei koskaan pidä irrallista "likaista" pianorullatilaa, jonka toisen paneelin klikkaus voi ylikirjoittaa.
- **Älykkäät, piilotetut oletukset + näkyvä resepti:** jos valitset "Suomenkielinen laulu", järjestelmä valitsee automaattisesti oikean laulumallin, sävellajin nuoteista, laulutagin ja tavu–nuotti-tarkistuksen — mutta halutessasi näet ja säädät joka ikisen parametrin reseptistä.

---

## 3. Mikseritaulu ja FX-arkkitehtuuri (filtterit, kompressorit, tilat)

Kun träkkilista palautetaan oikeaan rooliinsa — **miksausnäkymäksi** — filttereiden, EQ:n, kompressorien ja kaikujen pitää pysyä selkeinä ilman perinteisten DAW:ien 500 pikkunupin sekamelskaa.

### Suunnitteluperiaate: Pystysuuntainen Channel Strip + yksi alareunan FX-räkki
1. **Itse mikseritaulu (pystysuuntaiset kanavakaistat vierekkäin) pysyy superpuhtaana:**
   - **Yläosassa kompakti FX-pilleripino (3–5 riviä):** esim. `[HPF 90Hz]` → `[EQ]` → `[Comp -3 dB]` → `[Room 12%]`. Jokaisessa vain *on/off*-kytkin, raahattava järjestys ja kompressorissa pieni elävä vaimennuspalkki (gain reduction). Ei kymmeniä pikkunuppeja ruuhkauttamassa kanavaa.
   - **Keskellä 2–3 Send-liukua** yhteisiin tilabusseihin (esim. `Huonekaiku`, `Delay`) — kaikki soittimet saadaan samaan akustiseen tilaan ilman erillisiä kaikuja joka kanavalle.
   - **Alaosassa** Pan, Mute/Solo, iso **Fader** ja **Peak + LUFS-mittari**; oikeassa reunassa aina näkyvä **Master-bussi** (Glue Comp + Limiter + albumitason LUFS).
2. **Alareunan vaakasuuntainen FX-räkki (valitulle kanavalle):**
   - Klikkaamalla kanavaa tai FX-pilleriä alareunaan aukeaa yksi tilava signaaliketju vasemmalta oikealle: **`Ylipäästö / EQ` → `Kompressori` → `Sävy / Saturaatio` → `Tila`**.
   - Visuaalinen **EQ-käyrä live-spektrin päällä** (suora pisteiden raahaus) ja **kompressorin kynnys/ratio-käyrä**, jotta käyttäjä sekä näkee että kuulee vaikutuksen välittömästi.
3. **Sisäänrakennettu perus-Channel Strip + Mix-reseptit alkuperädatassa:**
   - 90 % miksauksesta on perusnelikkoa (*HPF + kevyt EQ + kompressori + pieni tila*) — ne ovat valmiina joka kanavassa ilman plugin-valikkorumbaa.
   - Koko FX-ketju on **non-destructive JSON-resepti alkuperädatassa** (ei koskaan tuhoa alkuperäistä neuro-raitaa), ja sen voi tallentaa uudelleenkäytettäväksi **Mix-reseptiksi** (esim. *"Suomi-indielaulu"*, *"Lämmin basso"*).
   - **Reaaliaikainen WebAudio-esikuuntelu + 1:1 offline-DSP:** selaimessa live-kuuntelu WebAudio-solmuilla (`BiquadFilterNode`, `DynamicsCompressorNode`, `ConvolverNode`) ilman GPU-viivettä, ja täsmälleen sama signaaliketju ajetaan 48 kHz master-viennissä.

---

## 4. Miten opimme lisää nykyisen DAW:n kanssa ennen DAW 2.0:n rakentamista?

Ennen kuin kirjoitetaan DAW 2.0 puhtaalta pöydältä, nykyistä DAW 1.0:aa kannattaa käyttää "laboratoriona" — korjataan vain ne muutamat asiat, jotka estävät kokeilun, tehdään sillä pari oikeaa pientä biisiluonnosta ja kirjataan tähän tiedostoon kaikki uudet kipukohdat:

### Pienet kokeilukorjaukset DAW 1.0 -laboratorioon (tehtävissä milloin vain paikallisesti)
- [x] Korjaa `selectTrack()` / pianorulla tiedostossa `src/daw_web/static/app.js` niin, että nuotit tallentuvat automaattisesti (debounce ~450 ms) eikä träkkipaneelin klikkaus koskaan pyyhi muokkauksia.
- [x] Korjaa vokaalirenderöinnin oletukset (`[Chorus]`, 32 askelta, `decoder_scale=0.82`, `lyric_lora_scale=1.0`, älä käytä laulu-LoRA:a instrumenteilla oletuksena).
- [x] Tallenna lyriikat aina myös raidan/fraasin symboliseen dataan (ei vain `take.provenance.params`-piiloon) ja palauta ne raitaa vaihdettaessa.

### Uusien havaintojen loki *(täydennetään kokeilujen myötä)*
- **2026-12-19 (`piano.daw`):**
  - Träkkipaneelin klikkaaminen kadotti pianorullaan syötetyt nuotit (`selectTrack` ylikirjoitti tallentamattoman tilan).
  - Alkuperädata (`provenance`) pitäisi olla koko ohjelman selkäranka, ei jälkikäteen lisätty debug-loki.
  - Träkkilista on liian hallitseva osa ohjelmaa — se kuuluu miksaukseen, mutta jokaisen musiikillisen elementin pakottaminen "träkiksi tai takeksi träkissä" haittaa säveltämistä.
  - Vokaalien saaminen hyviksi vaati liian monta piilokikkaa (tavu–nuotti-tiheys, `[Chorus]`, oikea sävellaji).
