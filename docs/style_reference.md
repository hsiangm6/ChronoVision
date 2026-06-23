# ChronoVision — 風格參考素材（RAG / Few-shot）

> 供 `prompt_expander.py` 注入 LLM Context，提升歷史風格 Prompt 品質。

---

## classical_europe — 古典歐洲

**描述：** 18 世紀歐洲新古典主義街景，石砌建築、馬車、柔和日光。

**範例 Prompt：**
```
18th century European neoclassical street scene, cobblestone road, horse-drawn carriages, limestone facades with symmetrical windows, soft golden daylight, atmospheric perspective, oil painting style, detailed architecture
```

**Negative：** `modern cars, skyscrapers, neon signs, photograph, blurry`

---

## impressionist — 印象派油畫

**描述：** 莫內風格印象派筆觸，光影斑駁、顏料質感。

**範例 Prompt：**
```
impressionist oil painting in the style of Claude Monet, visible brushstrokes, dappled sunlight, vibrant yet soft color palette, en plein air atmosphere, painterly texture, light reflecting on surfaces
```

**Negative：** `sharp digital render, photograph, flat colors, cartoon`

---

## edwardian — 愛德華時代

**描述：** 1900 年代英國／歐洲，煤煙氛圍、煤氣燈、復古色調。

**範例 Prompt：**
```
Edwardian era European city street circa 1905, gas lamp glow, coal smoke haze, sepia and muted tones, vintage photograph aesthetic rendered as oil painting, period clothing silhouettes, foggy atmosphere
```

**Negative：** `modern vehicles, LED lights, contemporary fashion, digital art`

---

## japanese_ukiyo — 浮世繪

**描述：** 葛飾北齋風格木版畫，平面構圖、粗線條、靛藍與朱紅。

**範例 Prompt：**
```
Japanese ukiyo-e woodblock print style, bold outlines, flat color areas, indigo blue and vermillion red, Hokusai influence, stylized waves and clouds, traditional composition, washi paper texture
```

**Negative：** `3D render, photograph, western perspective, realistic shading`

---

## medieval — 中世紀手稿

**描述：** 手抄本插畫風格，金箔裝飾、平面透視、宗教畫氛圍。

**範例 Prompt：**
```
medieval illuminated manuscript illustration, gold leaf accents, flat perspective, ornate decorative border, tempera paint on parchment, religious iconography atmosphere, rich ultramarine and crimson pigments
```

**Negative：** `photograph, 3D, modern elements, realistic perspective`

---

## cyberpunk_retro — 復古未來

**描述：** 1980 年代科幻插畫，霓虹、合成波色調（對照組）。

**範例 Prompt：**
```
1980s retro-futuristic sci-fi illustration, synthwave color palette, neon pink and cyan, grid landscape, airbrushed texture, vintage magazine cover style, dramatic lens flare
```

**Negative：** `photograph, minimalist, muted colors, medieval`

---

## Prompt 工程通用規則

1. 僅輸出英文，50–80 詞。
2. 保留原圖構圖與主體，僅改變時代質感與藝術風格。
3. 包含：風格名稱、光線、質感、色彩氛圍。
4. 不加解釋文字、不加 markdown 格式。
