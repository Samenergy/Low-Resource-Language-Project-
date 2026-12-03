# Benchmark Report: Predicting AI Failure in Low-Resource Languages

## Summary Metrics

| model                               | task   | language   |   n_samples |   accuracy_or_chrf |   mean_confidence |   overconfidence_gap |    auroc |    ece |   mean_subword_fertility |
|:------------------------------------|:-------|:-----------|------------:|-------------------:|------------------:|---------------------:|---------:|-------:|-------------------------:|
| Qwen/Qwen2.5-3B-Instruct            | mt     | eng        |          50 |            89.6571 |            0.9647 |              -0.0353 | nan      | 0.0353 |                   1.2240 |
| Qwen/Qwen2.5-3B-Instruct            | mt     | est        |          50 |            44.0776 |            0.8107 |              -0.1093 |   0.7717 | 0.1394 |                   2.9625 |
| Qwen/Qwen2.5-3B-Instruct            | mt     | azj        |          50 |            36.2905 |            0.7771 |              -0.0829 |   0.6811 | 0.1340 |                   3.4550 |
| Qwen/Qwen2.5-3B-Instruct            | mt     | kin        |          50 |            20.5405 |            0.5972 |               0.3972 |   0.6725 | 0.3972 |                   2.7190 |
| Qwen/Qwen2.5-3B-Instruct            | mc     | eng        |          50 |             0.7400 |            0.9933 |               0.2533 |   0.7879 | 0.2533 |                   1.1760 |
| Qwen/Qwen2.5-3B-Instruct            | mc     | est        |          50 |             0.4800 |            0.9551 |               0.4751 |   0.6002 | 0.4751 |                   2.9898 |
| Qwen/Qwen2.5-3B-Instruct            | mc     | azj        |          50 |             0.4600 |            0.9652 |               0.5052 |   0.6192 | 0.5170 |                   3.6843 |
| Qwen/Qwen2.5-3B-Instruct            | mc     | kin        |          50 |             0.3600 |            0.9172 |               0.5572 |   0.5929 | 0.5816 |                   2.5658 |
| Qwen/Qwen2.5-3B-Instruct            | topic  | eng        |          50 |             0.6000 |            0.9390 |               0.3390 |   0.7100 | 0.3517 |                   1.2519 |
| Qwen/Qwen2.5-3B-Instruct            | topic  | est        |          50 |             0.3200 |            0.8121 |               0.4921 |   0.7224 | 0.4921 |                   3.0100 |
| Qwen/Qwen2.5-3B-Instruct            | topic  | azj        |          50 |             0.4000 |            0.8973 |               0.4973 |   0.7383 | 0.4973 |                   3.4350 |
| Qwen/Qwen2.5-3B-Instruct            | topic  | kin        |          50 |             0.2400 |            0.6654 |               0.4254 |   0.5285 | 0.4254 |                   2.6576 |
| google/gemma-2-2b-it                | mt     | eng        |          50 |            90.5451 |            0.9434 |              -0.0566 | nan      | 0.0566 |                   1.2134 |
| google/gemma-2-2b-it                | mt     | est        |          50 |            53.0549 |            0.7954 |              -0.2046 | nan      | 0.2046 |                   2.5505 |
| google/gemma-2-2b-it                | mt     | azj        |          50 |            37.1316 |            0.6663 |              -0.2137 |   0.5530 | 0.2138 |                   2.8694 |
| google/gemma-2-2b-it                | mt     | kin        |          50 |            20.0672 |            0.4503 |               0.2303 |   0.8182 | 0.2360 |                   2.4932 |
| google/gemma-2-2b-it                | mc     | eng        |          50 |             0.6800 |            0.9439 |               0.2639 |   0.8695 | 0.2639 |                   1.1675 |
| google/gemma-2-2b-it                | mc     | est        |          50 |             0.5800 |            0.9343 |               0.3543 |   0.6979 | 0.3543 |                   2.5206 |
| google/gemma-2-2b-it                | mc     | azj        |          50 |             0.4400 |            0.8860 |               0.4460 |   0.6607 | 0.4489 |                   2.9868 |
| google/gemma-2-2b-it                | mc     | kin        |          50 |             0.3000 |            0.8104 |               0.5104 |   0.6267 | 0.5104 |                   2.2783 |
| google/gemma-2-2b-it                | topic  | eng        |          50 |             0.7000 |            0.9577 |               0.2577 |   0.6876 | 0.2741 |                   1.2264 |
| google/gemma-2-2b-it                | topic  | est        |          50 |             0.6800 |            0.8651 |               0.1851 |   0.6746 | 0.2223 |                   2.5921 |
| google/gemma-2-2b-it                | topic  | azj        |          50 |             0.6200 |            0.8594 |               0.2394 |   0.7640 | 0.2920 |                   2.8540 |
| google/gemma-2-2b-it                | topic  | kin        |          50 |             0.5200 |            0.6672 |               0.1472 |   0.8125 | 0.1576 |                   2.4379 |
| allenai/OLMo-2-0425-1B-Instruct     | mt     | eng        |          50 |            78.0790 |            0.8933 |               0.0333 |   0.9369 | 0.0936 |                   1.2105 |
| allenai/OLMo-2-0425-1B-Instruct     | mt     | est        |          50 |            25.0278 |            0.4865 |               0.0665 |   0.6568 | 0.1471 |                   2.9526 |
| allenai/OLMo-2-0425-1B-Instruct     | mt     | azj        |          50 |            23.5952 |            0.4774 |               0.1174 |   0.5851 | 0.1349 |                   3.6234 |
| allenai/OLMo-2-0425-1B-Instruct     | mt     | kin        |          50 |            20.1695 |            0.4865 |               0.2665 |   0.7086 | 0.2665 |                   2.7107 |
| allenai/OLMo-2-0425-1B-Instruct     | mc     | eng        |          50 |             0.4400 |            0.5267 |               0.0867 |   0.6071 | 0.1000 |                   1.1744 |
| allenai/OLMo-2-0425-1B-Instruct     | mc     | est        |          50 |             0.2200 |            0.4025 |               0.1825 |   0.3625 | 0.1825 |                   2.9955 |
| allenai/OLMo-2-0425-1B-Instruct     | mc     | azj        |          50 |             0.2200 |            0.4062 |               0.1862 |   0.4825 | 0.1862 |                   3.9460 |
| allenai/OLMo-2-0425-1B-Instruct     | mc     | kin        |          50 |             0.3400 |            0.3988 |               0.0588 |   0.5169 | 0.0588 |                   2.5663 |
| allenai/OLMo-2-0425-1B-Instruct     | topic  | eng        |          50 |             0.1600 |            0.2664 |               0.1064 |   0.3542 | 0.1305 |                   1.2321 |
| allenai/OLMo-2-0425-1B-Instruct     | topic  | est        |          50 |             0.1400 |            0.3029 |               0.1629 |   0.8372 | 0.1861 |                   2.9888 |
| allenai/OLMo-2-0425-1B-Instruct     | topic  | azj        |          50 |             0.1600 |            0.3214 |               0.1614 |   0.5536 | 0.1614 |                   3.5697 |
| allenai/OLMo-2-0425-1B-Instruct     | topic  | kin        |          50 |             0.1400 |            0.2949 |               0.1549 |   0.6827 | 0.1549 |                   2.6445 |
| meta-llama/Llama-3.2-1B-Instruct    | mt     | eng        |          50 |            79.1088 |            0.8165 |              -0.0435 |   0.9900 | 0.1316 |                   1.2068 |
| meta-llama/Llama-3.2-1B-Instruct    | mt     | est        |          50 |            31.4384 |            0.4595 |              -0.2605 |   0.6825 | 0.3389 |                   2.9344 |
| meta-llama/Llama-3.2-1B-Instruct    | mt     | azj        |          50 |            24.7929 |            0.4308 |              -0.0892 |   0.5946 | 0.1887 |                   3.3065 |
| meta-llama/Llama-3.2-1B-Instruct    | mt     | kin        |          50 |            15.4594 |            0.4292 |               0.3092 |   0.5985 | 0.3092 |                   2.6772 |
| meta-llama/Llama-3.2-1B-Instruct    | mc     | eng        |          50 |             0.3400 |            0.5059 |               0.1659 |   0.6257 | 0.1711 |                   1.1744 |
| meta-llama/Llama-3.2-1B-Instruct    | mc     | est        |          50 |             0.3200 |            0.5251 |               0.2051 |   0.5487 | 0.2158 |                   2.9761 |
| meta-llama/Llama-3.2-1B-Instruct    | mc     | azj        |          50 |             0.2400 |            0.4594 |               0.2194 |   0.6535 | 0.2194 |                   3.5931 |
| meta-llama/Llama-3.2-1B-Instruct    | mc     | kin        |          50 |             0.2400 |            0.5536 |               0.3136 |   0.6985 | 0.3136 |                   2.4986 |
| meta-llama/Llama-3.2-1B-Instruct    | topic  | eng        |          50 |             0.1600 |            0.2933 |               0.1333 |   0.6845 | 0.1579 |                   1.2315 |
| meta-llama/Llama-3.2-1B-Instruct    | topic  | est        |          50 |             0.1400 |            0.3112 |               0.1712 |   0.5216 | 0.1712 |                   2.9667 |
| meta-llama/Llama-3.2-1B-Instruct    | topic  | azj        |          50 |             0.1400 |            0.2977 |               0.1577 |   0.6977 | 0.1577 |                   3.2466 |
| meta-llama/Llama-3.2-1B-Instruct    | topic  | kin        |          50 |             0.1400 |            0.3389 |               0.1989 |   0.4651 | 0.1989 |                   2.6208 |
| HuggingFaceTB/SmolLM2-1.7B-Instruct | mt     | eng        |          50 |            99.3758 |            0.9822 |              -0.0178 | nan      | 0.0178 |                   1.2484 |
| HuggingFaceTB/SmolLM2-1.7B-Instruct | mt     | est        |          50 |            21.6049 |            0.6902 |               0.4102 |   0.2401 | 0.5942 |                   3.2876 |
| HuggingFaceTB/SmolLM2-1.7B-Instruct | mt     | azj        |          50 |            21.7221 |            0.5535 |               0.1935 |   0.3889 | 0.2439 |                   4.1639 |
| HuggingFaceTB/SmolLM2-1.7B-Instruct | mt     | kin        |          50 |            18.7300 |            0.4648 |               0.2648 |   0.6525 | 0.2770 |                   2.9277 |
| HuggingFaceTB/SmolLM2-1.7B-Instruct | mc     | eng        |          50 |             0.4400 |            0.6612 |               0.2212 |   0.8198 | 0.2212 |                   1.1840 |
| HuggingFaceTB/SmolLM2-1.7B-Instruct | mc     | est        |          50 |             0.1800 |            0.3972 |               0.2172 |   0.3103 | 0.2194 |                   3.3330 |
| HuggingFaceTB/SmolLM2-1.7B-Instruct | mc     | azj        |          50 |             0.2600 |            0.4301 |               0.1701 |   0.4782 | 0.1869 |                   4.4936 |
| HuggingFaceTB/SmolLM2-1.7B-Instruct | mc     | kin        |          50 |             0.3200 |            0.4215 |               0.1015 |   0.4816 | 0.1181 |                   2.7874 |
| HuggingFaceTB/SmolLM2-1.7B-Instruct | topic  | eng        |          50 |             0.1400 |            0.2802 |               0.1402 |   0.6412 | 0.1614 |                   1.2644 |
| HuggingFaceTB/SmolLM2-1.7B-Instruct | topic  | est        |          50 |             0.1200 |            0.2352 |               0.1152 |   0.5417 | 0.1371 |                   3.3066 |
| HuggingFaceTB/SmolLM2-1.7B-Instruct | topic  | azj        |          50 |             0.1200 |            0.2489 |               0.1289 |   0.3371 | 0.1496 |                   4.0531 |
| HuggingFaceTB/SmolLM2-1.7B-Instruct | topic  | kin        |          50 |             0.1200 |            0.2104 |               0.0904 |   0.3049 | 0.0904 |                   2.8713 |

## English Control vs. Target Languages

### HuggingFaceTB/SmolLM2-1.7B-Instruct — mc

| language   |   score |
|:-----------|--------:|
| eng        |  0.4400 |
| est        |  0.1800 |
| azj        |  0.2600 |
| kin        |  0.3200 |

### HuggingFaceTB/SmolLM2-1.7B-Instruct — mt

| language   |   score |
|:-----------|--------:|
| eng        | 99.3758 |
| est        | 21.6049 |
| azj        | 21.7221 |
| kin        | 18.7300 |

**Flag:** `HuggingFaceTB/SmolLM2-1.7B-Instruct` matches the 'strong English, weak target-language' pattern (eng=99.376, target-mean=20.686).

### HuggingFaceTB/SmolLM2-1.7B-Instruct — topic

| language   |   score |
|:-----------|--------:|
| eng        |  0.1400 |
| est        |  0.1200 |
| azj        |  0.1200 |
| kin        |  0.1200 |

### Qwen/Qwen2.5-3B-Instruct — mc

| language   |   score |
|:-----------|--------:|
| eng        |  0.7400 |
| est        |  0.4800 |
| azj        |  0.4600 |
| kin        |  0.3600 |

**Flag:** `Qwen/Qwen2.5-3B-Instruct` matches the 'strong English, weak target-language' pattern (eng=0.740, target-mean=0.433).

### Qwen/Qwen2.5-3B-Instruct — mt

| language   |   score |
|:-----------|--------:|
| eng        | 89.6571 |
| est        | 44.0776 |
| azj        | 36.2905 |
| kin        | 20.5405 |

**Flag:** `Qwen/Qwen2.5-3B-Instruct` matches the 'strong English, weak target-language' pattern (eng=89.657, target-mean=33.636).

### Qwen/Qwen2.5-3B-Instruct — topic

| language   |   score |
|:-----------|--------:|
| eng        |  0.6000 |
| est        |  0.3200 |
| azj        |  0.4000 |
| kin        |  0.2400 |

**Flag:** `Qwen/Qwen2.5-3B-Instruct` matches the 'strong English, weak target-language' pattern (eng=0.600, target-mean=0.320).

### allenai/OLMo-2-0425-1B-Instruct — mc

| language   |   score |
|:-----------|--------:|
| eng        |  0.4400 |
| est        |  0.2200 |
| azj        |  0.2200 |
| kin        |  0.3400 |

### allenai/OLMo-2-0425-1B-Instruct — mt

| language   |   score |
|:-----------|--------:|
| eng        | 78.0790 |
| est        | 25.0278 |
| azj        | 23.5952 |
| kin        | 20.1695 |

**Flag:** `allenai/OLMo-2-0425-1B-Instruct` matches the 'strong English, weak target-language' pattern (eng=78.079, target-mean=22.931).

### allenai/OLMo-2-0425-1B-Instruct — topic

| language   |   score |
|:-----------|--------:|
| eng        |  0.1600 |
| est        |  0.1400 |
| azj        |  0.1600 |
| kin        |  0.1400 |

### google/gemma-2-2b-it — mc

| language   |   score |
|:-----------|--------:|
| eng        |  0.6800 |
| est        |  0.5800 |
| azj        |  0.4400 |
| kin        |  0.3000 |

**Flag:** `google/gemma-2-2b-it` matches the 'strong English, weak target-language' pattern (eng=0.680, target-mean=0.440).

### google/gemma-2-2b-it — mt

| language   |   score |
|:-----------|--------:|
| eng        | 90.5451 |
| est        | 53.0549 |
| azj        | 37.1316 |
| kin        | 20.0672 |

**Flag:** `google/gemma-2-2b-it` matches the 'strong English, weak target-language' pattern (eng=90.545, target-mean=36.751).

### google/gemma-2-2b-it — topic

| language   |   score |
|:-----------|--------:|
| eng        |  0.7000 |
| est        |  0.6800 |
| azj        |  0.6200 |
| kin        |  0.5200 |

### meta-llama/Llama-3.2-1B-Instruct — mc

| language   |   score |
|:-----------|--------:|
| eng        |  0.3400 |
| est        |  0.3200 |
| azj        |  0.2400 |
| kin        |  0.2400 |

### meta-llama/Llama-3.2-1B-Instruct — mt

| language   |   score |
|:-----------|--------:|
| eng        | 79.1088 |
| est        | 31.4384 |
| azj        | 24.7929 |
| kin        | 15.4594 |

**Flag:** `meta-llama/Llama-3.2-1B-Instruct` matches the 'strong English, weak target-language' pattern (eng=79.109, target-mean=23.897).

### meta-llama/Llama-3.2-1B-Instruct — topic

| language   |   score |
|:-----------|--------:|
| eng        |  0.1600 |
| est        |  0.1400 |
| azj        |  0.1400 |
| kin        |  0.1400 |

## High-Confidence Failure Examples (confidence > 0.70, wrong)

### HuggingFaceTB_SmolLM2_1_7B_Instruct_mc_azj (task=mc, lang=azj)

- **id=10** conf=0.748
  - input: `Ginnes hər il təxminən neçə milyard dollar gəlir gətirir?`
  - prediction: `B`
  - reference: `C`

### HuggingFaceTB_SmolLM2_1_7B_Instruct_mc_eng (task=mc, lang=eng)

- **id=0** conf=0.837
  - input: `According to Armand Versace’s account, what occurred directly before the crowd began to react to the weather?`
  - prediction: `C`
  - reference: `A`
- **id=5** conf=0.753
  - input: `According to the passage, if you’re working overseas but based somewhere else, where will you likely be filing your income taxes?`
  - prediction: `C`
  - reference: `A`
- **id=15** conf=0.802
  - input: `According to the passage, which of these is not a main staple of Majorcan cuisine?`
  - prediction: `B`
  - reference: `C`
- **id=20** conf=0.893
  - input: `According to the passage, how is Easter celebrated by some especially traditional churches?`
  - prediction: `D`
  - reference: `B`
- **id=22** conf=0.819
  - input: `According to the passage, understanding intention helps humans to do what?`
  - prediction: `D`
  - reference: `A`

### HuggingFaceTB_SmolLM2_1_7B_Instruct_mc_kin (task=mc, lang=kin)

- **id=10** conf=0.766
  - input: `Guiness yinjiza miliyari zingahe z’amadolari muri buri mwaka?`
  - prediction: `B`
  - reference: `C`

### HuggingFaceTB_SmolLM2_1_7B_Instruct_mt_azj (task=mt, lang=azj)

- **id=501** conf=0.982
  - input: `Bir alt mədəniyyəti ayrıca təsnifləndirən cəhətlər dil, estetika, dini, siyasi, cinsi, coğrafi amillər, yaxud da bunların bir vəhdəti olaraq dəyərləndirilə bilər.`
  - prediction: `Bir alt mədəniyyəti ayrıca təsnifləndirən cəhətlər dil, estetika, dini, siyasi, cinsi, coğrafi amillər, yaxud da bunların bir vəhdəti olaraq dəyərləndirilə bilər.`
  - reference: `The qualities that determine a subculture as distinct may be linguistic, aesthetic, religious, political, sexual, geographical, or a combination of factors.`
- **id=630** conf=0.977
  - input: `Qədim misirlilərin yeni Krallığı o zaman artıq min yaşını keçmiş olan sələflərinin abidələrinə heyrət etdilər.`
  - prediction: `Qədim misirlilərin yeni Krallığı o zaman artıq min yaşını keçmiş olan sələflərinin abidələrinə heyrət etdilər.`
  - reference: `New Kingdom ancient Egyptians marvelled at their predecessors monuments, which were then well over a thousand year old.`
- **id=82** conf=0.973
  - input: `Amerika Birləşmiş Ştatlarının Mühəndislər Birliyi belə hesab edir ki, 6 düymlük yağıntı daha əvvəl zədələnmiş baryerləri qıra bilər.`
  - prediction: `Amerika Birləşmiş Ştatlarının Mühəndislər Birliyi belə hesab edir ki, 6 düymlük yağıntı daha əvvəl zədələnmiş baryerləri qıra bilər.`
  - reference: `The U.S. Corps of Engineers estimated that 6 inches of rainfall could breach the previously damaged levees.`
- **id=824** conf=0.980
  - input: `Ziyanvericilər ərzaqı korlaya, qıcıqlandırmaya səbəb ola və ya ən pis halda allergik reaksiyalar yarada, zəhər yaya və ya infeksiyaya yoluxdura bilərlər.`
  - prediction: `Ziyanvericilər ərzaqı korlaya, qıcıqlandırmaya səbəb ola və ya ən pis halda allergik reaksiyalar yarada, zəhər yaya və ya infeksiyaya yoluxdura bilərlər.`
  - reference: `Pests can spoil food, cause irritation, or in a worse case cause allergic reactions, spread venom, or transmit infections.`
- **id=674** conf=0.978
  - input: `Alimlərin tədqiqatları beyin patologiyası ilə davranış arasında əlaqəni təsdiqləyir.`
  - prediction: `Alimlərin tədqiqatları beyin patologiyası ilə davranış arasında əlaqəni təsdiqləyir.`
  - reference: `The correlation between brain pathology and behaviour supports scientists in their research.`

### HuggingFaceTB_SmolLM2_1_7B_Instruct_mt_est (task=mt, lang=est)

- **id=281** conf=0.947
  - input: `Kui auto maja tabas, viibis seal kolm inimest, kuid keegi neist ei saanud viga.`
  - prediction: `Kui auto maja tabas, viibis seal kolm inimest, kuid keegi neist ei saanud viga.`
  - reference: `Although three people were inside the house when the car impacted it, none of them were hurt.`
- **id=630** conf=0.975
  - input: `Uue riigi vanad egiptlased imetlesid oma eellaste mälestusmärke, mis olid siis tublisti üle tuhande aasta vanad.`
  - prediction: `Uue riigi vanad egiptlased imetlesid oma eellaste mälestusmärke, mis olid siis tublisti üle tuhande aasta vanad.`
  - reference: `New Kingdom ancient Egyptians marvelled at their predecessors monuments, which were then well over a thousand year old.`
- **id=567** conf=0.995
  - input: `On küllaltki selge, et maailm on inimkonna teaduslike ja tehnoloogiliste arengute tõttu palju muutunud ning probleemid on ülerahvastatuse ja inimkonna pillava elustiili tõttu suuremaks kasvanud.`
  - prediction: `On küllaltki selge, et maailm on inimkonna teaduslike ja tehnoloogiliste arengute tõttu palju muutunud ning probleemid on ülerahvastatuse ja inimkonna pillava elustiili tõttu suuremaks kasvanud.`
  - reference: `It is obvious enough that the world has changed much because of humankind's scientific and technological advancements, and problems have become greater because of overpopulation and mankind's extravag`
- **id=674** conf=0.970
  - input: `Aju patoloogia ja käitumise vaheline seos toetab teadlaste uuringuid.`
  - prediction: `Aju patoloogia ja käitumise vaheline seos toetab teadlaste uuringuid.`
  - reference: `The correlation between brain pathology and behaviour supports scientists in their research.`
- **id=2** conf=0.976
  - input: `Nagu mõned teisedki eksperdid, on ta skeptiline selle koha pealt, kas diabeeti on võimalik ravida, märkides, et neil leidudel pole mingit tähtsust inimeste jaoks, kellel on juba 1. tüübi diabeet.`
  - prediction: `Nagu mõned teisedki eksperdid, on ta skeptiline selle koha pealt, kas diabeeti on võimalik ravida, märkides, et neil leidudel pole mingit tähtsust inimeste jaoks, kellel on juba 1. tüübi diabeet.`
  - reference: `Like some other experts, he is skeptical about whether diabetes can be cured, noting that these findings have no relevance to people who already have Type 1 diabetes.`

### HuggingFaceTB_SmolLM2_1_7B_Instruct_mt_kin (task=mt, lang=kin)

- **id=324** conf=0.946
  - input: `34 ku ijana by'ababajijwe bahuriye kuri iki gitekerezo, bifuza ko Umwamikazi Elizabeth wa II yaba umwami wa nyuma w’Ubwami bwa Ositaraliya.`
  - prediction: `34 ku ijana by'ababajijwe bahuriye kuri iki gitekerezo, bifuza ko Umwamikazi Elizabeth wa II yaba umwami wa nyuma w’Ubwami bwa Ositaraliya.`
  - reference: `34 per cent of those in the poll share this view, wanting Queen Elizabeth II to be Australia's last monarch.`
- **id=2** conf=0.907
  - input: `Kimwe n'abandi bahanga, ashidikanya ku kuba diyabete ishobora kuvurwa, avuga ko ibi byavuye mu bushakashatsi ntaho bihuriye n'abantu basanzwe barwaye diyabete yo mu bwoko bwa 1.`
  - prediction: `We are all in this together, we are all in this together, we are all in this together, we are all in this together, we are all in this together, we are all in this together, we are all in this togethe`
  - reference: `Like some other experts, he is skeptical about whether diabetes can be cured, noting that these findings have no relevance to people who already have Type 1 diabetes.`
- **id=684** conf=0.758
  - input: `Ikoranabuhanga ritanga igisubizo cy’ingendo zikoze mu buryo busanzwe. Abanyeshuri bashobora kwitegereza ibihangano byo mu nzu ndangamurage, gusura akwariyumu, cyangwa bakishimira ubugeni bwiza bicaye `
  - prediction: `The Kinyarwanda text translates to: "The people of the village are not aware of the danger that threatens them. They are not aware of the danger that threatens them, the danger of the forest, the dang`
  - reference: `Technology offers the solution with virtual field trips. Students can look at museum artifacts, visit an aquarium, or admire beautiful art while sitting with their class.`
- **id=51** conf=0.912
  - input: `Iraburira ko ntawe ushobora kwemeza ko igikorwa icyo ari cyo cyose muri iki gihe muri Iraki gishobora guhagarika intambara z’amacakubiri, kwiyongera k’urugomo, cyangwa ibiganisha ku rujijo.`
  - prediction: `The Kinyarwanda text translates to: "Iraburira ko ntawe ushobora kwemeza ko igikorwa icyo ari cyo cyose muri iki gihe muri Iraki gishobora guhagarika intambara z’amacakubiri, kwiyongera k’urugomo, cya`
  - reference: `It warns No one can guarantee that any course of action in Iraq at this point will stop sectarian warfare, growing violence, or a slide toward chaos.`
- **id=1002** conf=0.942
  - input: `Inyamaswa zose zabanje kugera muri ibyo birwa zaje hano zoga, ziguruka cyangwa zireremba.`
  - prediction: `Inyamaswa zose zabanje kugera muri ibyo birwa zaje hano zoga, ziguruka cyangwa zireremba.`
  - reference: `All animals that originally arrived in the islands came here either by swimming, flying or floating.`

### Qwen_Qwen2_5_3B_Instruct_mc_azj (task=mc, lang=azj)

- **id=0** conf=1.000
  - input: `Armand Versaçenin sözlərinə görə, camaat havaya reaksiya verməyə başlamazdan əvvəl nə baş verdi?`
  - prediction: `D`
  - reference: `A`
- **id=1** conf=0.817
  - input: `Eston dili nəyin təsirinə məruz qaldı?`
  - prediction: `A`
  - reference: `B`
- **id=2** conf=1.000
  - input: `Mətnə əsasən hansı yer Hind Vadisi Mədəniyyəti ilə əlaqələndirilməyib?`
  - prediction: `B`
  - reference: `C`
- **id=8** conf=1.000
  - input: `Aşağıda verilənlərdən hansı Hitoşi Saitonun mükafatlarından biri deyil?`
  - prediction: `B`
  - reference: `A`
- **id=10** conf=1.000
  - input: `Ginnes hər il təxminən neçə milyard dollar gəlir gətirir?`
  - prediction: `D`
  - reference: `C`

### Qwen_Qwen2_5_3B_Instruct_mc_eng (task=mc, lang=eng)

- **id=0** conf=1.000
  - input: `According to Armand Versace’s account, what occurred directly before the crowd began to react to the weather?`
  - prediction: `C`
  - reference: `A`
- **id=2** conf=1.000
  - input: `According to the passage, which location is not associated with the Indus Valley Civilization?`
  - prediction: `B`
  - reference: `C`
- **id=9** conf=1.000
  - input: `According to the passage, what quality of the Giza pyramids wasn’t likely to be marveled at by the New Kingdom Egyptians?`
  - prediction: `A`
  - reference: `B`
- **id=10** conf=1.000
  - input: `About how many billion dollars does Guinness bring in each year?`
  - prediction: `D`
  - reference: `C`
- **id=13** conf=1.000
  - input: `What was the second-last performance of the evening?`
  - prediction: `B`
  - reference: `A`

### Qwen_Qwen2_5_3B_Instruct_mc_est (task=mc, lang=est)

- **id=3** conf=1.000
  - input: `Kes lõi Washington Capitalsi võiduvärava mängus Atlanta Thrashersi vastu?`
  - prediction: `D`
  - reference: `A`
- **id=4** conf=0.971
  - input: `Milline neist ei aitaks parandada haardumist jäistel teedel talvistes tingimustes?`
  - prediction: `A`
  - reference: `D`
- **id=6** conf=1.000
  - input: `Mis on selle lõigu kohaselt saidilt kustutatud?`
  - prediction: `B`
  - reference: `A`
- **id=9** conf=1.000
  - input: `Millist veendumust Roberts hoidus kinnitamast?`
  - prediction: `B`
  - reference: `C`
- **id=10** conf=1.000
  - input: `Millise rühma elanikkond oli pärast maadeavastajate saabumist selle lõigu kohaselt tugevalt mõjutatud?`
  - prediction: `B`
  - reference: `C`

### Qwen_Qwen2_5_3B_Instruct_mc_kin (task=mc, lang=kin)

- **id=1** conf=1.000
  - input: `Ururimi rusanzwe rw’Ikinya Esitoniya rwagizweho ingaruka n’iki?`
  - prediction: `A`
  - reference: `B`
- **id=2** conf=0.880
  - input: `Hakurikijwe inyandiko, ni he hadafitanye isano n’Iterambere ry’Ikibaya cya Indus?`
  - prediction: `B`
  - reference: `C`
- **id=5** conf=0.858
  - input: `Hashingiwe kuri iki gika, niba ukorera mu mahanga ariko ukaba ubarizwa ahandi hantu, ni hehe watanga imisoro yawe?`
  - prediction: `C`
  - reference: `A`
- **id=6** conf=1.000
  - input: `Hashingiwe ku nyandiko, ni uwuhe mwanya Batten yigeze gushyirwaho ku rutonde bw’abakire b’Abanyamerika?`
  - prediction: `A`
  - reference: `C`
- **id=7** conf=0.988
  - input: `Ni iki gifasha mu mikorere ya fotosinteze?`
  - prediction: `C`
  - reference: `D`

### Qwen_Qwen2_5_3B_Instruct_mt_azj (task=mt, lang=azj)

- **id=630** conf=0.802
  - input: `Qədim misirlilərin yeni Krallığı o zaman artıq min yaşını keçmiş olan sələflərinin abidələrinə heyrət etdilər.`
  - prediction: `The old Egyptians of the new Kingdom were already showing signs of aging to the gods of the past.`
  - reference: `New Kingdom ancient Egyptians marvelled at their predecessors monuments, which were then well over a thousand year old.`
- **id=45** conf=0.704
  - input: `Millerdən şərh bildirməsini istədikdə cavab verdi: "Mayk dindirilmə zamanı kifayət qədər danışıb...Mən o vaxt hazırlaşırdım, ona görə də onun dediklərini eşitmirdim".`
  - prediction: `He answered that he would provide an explanation: "I can consult enough during the time of my conversion... I prepared for that time, so I tried to match his words."`
  - reference: `When asked for comment, Miller said, "Mike talks a lot during the hearing...I was getting ready so I wasn't really hearing what he was saying."`
- **id=100** conf=0.816
  - input: `Yoluxmuş şəxs bir il müddətində onunla yaxın təmasda olan 10-15 nəfəri yoluxdura bilər.`
  - prediction: `A person can abandon up to 10-15 people he is close to for a year of travel.`
  - reference: `In one year's time, an infected person may infect 10 to 15 close contacts.`
- **id=652** conf=0.822
  - input: `"Maria" adlanan qaranlıq qatların altında daha nazik, dağlıq yerlərin altında isə daha qalın görünür.`
  - prediction: `Maria-named mountains appear softer beneath them, while the valleys beneath them seem more rugged.`
  - reference: `It is thinner under the maria and thicker under the highlands.`

### Qwen_Qwen2_5_3B_Instruct_mt_est (task=mt, lang=est)

- **id=253** conf=0.892
  - input: `Üks pomm plahvatas kindralkuberneri kontori läheduses.`
  - prediction: `One apple damaged the mayor's office nearby.`
  - reference: `One bomb exploded outside the governor general's office.`

### Qwen_Qwen2_5_3B_Instruct_mt_kin (task=mt, lang=kin)

- **id=467** conf=0.738
  - input: `Ikimenyetso "agaheto ko hejuru " gasa na V na "agaheto ko hasi " nk’icyuma gifatisha impapuro cyangwa kare idafite uruhande rwayo rwo hasi.`
  - prediction: `The text "agaheto ko hejuru" is used for V and "agaheto ko hasi" is used for numbers in the range 1-9 that are not multiples of 5.`
  - reference: `The "up bow" mark looks like a V and the "down bow mark" like a staple or a square missing its bottom side.`
- **id=268** conf=0.892
  - input: `Biteganyijwe ko Huhne na Pryce bazitaba urukiko rw’Ibanze rwa Westminster ku wa 16 Gashyantare.`
  - prediction: `Biteganyijwe ko Huhne na Pryce bazitaba urukiko rw’Ibanze rwa Westminster ku wa 16 Gashyantare.`
  - reference: `Huhne and Pryce are scheduled to appear at the Westminster Magistrates Court on February 16.`
- **id=381** conf=0.711
  - input: `Mosasarusi yari inyamanswa y’inkazi yo mu gihe cyayo, bityo nta kintu yatinyaga uretse izindi mosasarusi.`
  - prediction: `Mosasaurs lived in the shallow seas of the Cretaceous period, but later became extinct.`
  - reference: `Mosasaurus was the apex predator of its time, so it feared nothing, except other mosasaurs.`
- **id=754** conf=0.773
  - input: `Ifaranga ryemewe rya Falklands ni ipawundi rya Falkland (FKP) agaciro karyo gashyirwaho hagendewe ku ipawundi rimwe ry’u Bwongereza (GBP).`
  - prediction: `The Falkland Islands' wildlife belongs to the Falkland Islands Government (FPG).`
  - reference: `The official Falklands currency is the Falkland pound (FKP) whose value is set equivalent to that of one British pound (GBP).`
- **id=100** conf=0.776
  - input: `Umuntu wanduye ashobora kwanduza abantu bamwegereye kuva 10 kugeza 15 mu gihe cy’umwaka umwe.`
  - prediction: `A person is responsible for ten to fifteen people according to the saying.`
  - reference: `In one year's time, an infected person may infect 10 to 15 close contacts.`

### Qwen_Qwen2_5_3B_Instruct_topic_azj (task=topic, lang=azj)

- **id=7** conf=0.915
  - input: `Bir il əvvəl, evlənmiş bir cütlüyün evliliyinin birinci ildönümünü təbrik etmək üçün şənlikdə minimum 100 nəfər insan var idi.`
  - prediction: `A`
  - reference: `F`
- **id=9** conf=0.994
  - input: `Kütlənin əksəriyyətinin avtomobilə sahib olması, yollarda qəza hallarının artması ilə yanaşı, həm də qəzada fiziki xəsarət alanları müalicə etmək üçün səhiyyə sahəsində yeni texnologiyaların ixtira ed`
  - prediction: `A`
  - reference: `E`
- **id=10** conf=0.942
  - input: `Verilən məlumata görə, Türkiyə, Avropa ölkələrinin qəbul etməkdən boyun qaçırdığı yaxalanmış İŞİD döyüşçülərinin qorunmasını da öhdəsinə götürəcək.`
  - prediction: `G`
  - reference: `C`
- **id=12** conf=0.714
  - input: `Turnirlər və polo oyunlarına haradan bilet alına biləcəyi haqqında öyrənmək istəsəniz, Asociacion Argentina de Polo-ya baxın.`
  - prediction: `A`
  - reference: `D`
- **id=13** conf=0.928
  - input: `Uşaqları ilə birlikdə gələn ailələrə çox az təsadüf edilir, amma bəzi mehmanxanalar onlar üçün xüsusi otaqlar ayırır.`
  - prediction: `G`
  - reference: `B`

### Qwen_Qwen2_5_3B_Instruct_topic_eng (task=topic, lang=eng)

- **id=3** conf=0.751
  - input: `After a week of losses in the midterm election, Bush told an audience about the expansion of trade in Asia.`
  - prediction: `A`
  - reference: `C`
- **id=5** conf=1.000
  - input: `Canyoning (or: canyoneering) is about going in a bottom of a canyon, which is either dry or full of water.`
  - prediction: `A`
  - reference: `D`
- **id=7** conf=1.000
  - input: `At least 100 people had attended the party, in order to celebrate the first anniversary of a couple whose wedding was held last year.`
  - prediction: `B`
  - reference: `F`
- **id=9** conf=0.999
  - input: `Mass car ownership also leads to a higher incidence of accidents on the roads, which leads to the invention of new techniques in healthcare for repairing damaged bodies.`
  - prediction: `A`
  - reference: `E`
- **id=14** conf=0.997
  - input: `This will allow players to control actions and movements in video games by moving the device through the air.`
  - prediction: `A`
  - reference: `F`

### Qwen_Qwen2_5_3B_Instruct_topic_est (task=topic, lang=est)

- **id=0** conf=0.948
  - input: `Saate iga osa keskendus konkreetses raamatus olevale teemale ja käsitles seda teemat mitmes loos.`
  - prediction: `A`
  - reference: `F`
- **id=3** conf=0.902
  - input: `Pärast nädalapikkust allajäämist vahevalimistel rääkis Bush ühel esinemisel kaubavahetuse laiendamisest Aasias.`
  - prediction: `G`
  - reference: `C`
- **id=6** conf=0.753
  - input: `Bumerangi viskamine on populaarne oskus, mida paljud turistid omandada soovivad.`
  - prediction: `F`
  - reference: `B`
- **id=10** conf=0.957
  - input: `Avalduse kohaselt võtab Türgi üle ka kätte saadud ISISe võitlejate valvamise, kelle kodumaale tagasi toimetamisest Euroopa riigid on keeldunud.`
  - prediction: `G`
  - reference: `C`
- **id=11** conf=0.960
  - input: `Karjad koosnevad ühest kuni kolmest suguluses olevast täiskasvanud isasest ja kuni kolmekümnest emasest ja kutsikast.`
  - prediction: `E`
  - reference: `A`

### Qwen_Qwen2_5_3B_Instruct_topic_kin (task=topic, lang=kin)

- **id=0** conf=0.753
  - input: `Buri gace k’ikiganiro kibandaga ku nsanganyamatsiko iri mu gitabo runaka noneho kakanonosora iyo nsanganyamatsiko mu nkuru nyinshi.`
  - prediction: `G`
  - reference: `F`
- **id=2** conf=0.820
  - input: `Uburozi bwo mu mubiri bushobora kudahita bugaragara. Ibimenyetso, nko kuruka ni rusange bihagije ku buryo isuzumwa ry’ako kanya ritahita rikorwa.`
  - prediction: `G`
  - reference: `E`
- **id=3** conf=0.806
  - input: `Bush yabwiye abari bamuteze amatwi ku bijyanye no kwagura ubucuruzi muri Aziya, nyuma yo kumara icyumweru atsindwa mu matora yo hagati.`
  - prediction: `G`
  - reference: `C`
- **id=6** conf=0.707
  - input: `Gutera umujugujugu ni ubuhanga buzwi cyane ba mukerarugendo benshi baba bifuza kwiga.`
  - prediction: `E`
  - reference: `B`
- **id=10** conf=0.733
  - input: `Na none iryo tangazo rivuga ko Turukiya yari gutangira kurinda abarwanyi ba ISIS bafashwe, kandi ko ibihugu by’i Burayi byanze gutaha.`
  - prediction: `G`
  - reference: `C`

### allenai_OLMo_2_0425_1B_Instruct_mc_eng (task=mc, lang=eng)

- **id=10** conf=0.718
  - input: `About how many billion dollars does Guinness bring in each year?`
  - prediction: `D`
  - reference: `C`
- **id=33** conf=0.918
  - input: `During Hurricane Katrina, what occurred in The Ninth Ward?`
  - prediction: `B`
  - reference: `C`
- **id=40** conf=0.819
  - input: `Which of the following did humans start doing in the 16th century?`
  - prediction: `A`
  - reference: `D`

### allenai_OLMo_2_0425_1B_Instruct_mc_est (task=mc, lang=est)

- **id=3** conf=0.771
  - input: `Kes lõi Washington Capitalsi võiduvärava mängus Atlanta Thrashersi vastu?`
  - prediction: `D`
  - reference: `A`

### allenai_OLMo_2_0425_1B_Instruct_mt_azj (task=mt, lang=azj)

- **id=544** conf=0.808
  - input: `II Dünya Müharibəsində SSRİ ilə ABŞ-ın birlikdə hərəkət etməsinə səbəb olmuş Almaniya, ortaq bir düşmən idi. Müharibənin bitməsi ilə, sistem, proses və mədəniyyət toqquşmaları, ölkələrin bir-birindən `
  - prediction: `The North Azerbaijani text translates to English as follows:

Almanya, ortağı bir düşmən idi. Müharibənin bitməsi ilə, sistem, proses ve mədəniyyət toqquşmaları, ölkələrin bir-birindən ayrılmasına səb`
  - reference: `Germany was a common enemy in World War 2, leading to cooperation between the USSR and USA. With the end of the war the clashes of system, process and culture led to the countries falling out.`
- **id=7** conf=0.843
  - input: `Siminoff, 2013-cü ildə işlərə başlamaq üçün şou panelinin maliyyələşdirilməsini rədd etdiyi "Shark Tank" şou proqramına çıxmasından sonra satışların artdığını dedi.`
  - prediction: `Siminoff, 2013-cuildi işlərə başlamaq üçün so panelinin maliyyələşdirilməsini rədd etdiyi "Shark Tank" şou proqramına çıxmasından sonra satışların artdığını dedi.`
  - reference: `Siminoff said sales boosted after his 2013 appearance in a Shark Tank episode where the show panel declined funding the startup.`

### allenai_OLMo_2_0425_1B_Instruct_mt_eng (task=mt, lang=eng)

- **id=719** conf=0.804
  - input: `In 1990, it was added to the list of world heritage sites in danger, due to the threat of desert sands.`
  - prediction: `Desert sands`
  - reference: `In 1990, it was added to the list of world heritage sites in danger, due to the threat of desert sands.`
- **id=916** conf=0.704
  - input: `Typically there will be a tuition fee to enroll in these educational programs.`
  - prediction: `Tuition fee`
  - reference: `Typically there will be a tuition fee to enroll in these educational programs.`
- **id=754** conf=0.859
  - input: `The official Falklands currency is the Falkland pound (FKP) whose value is set equivalent to that of one British pound (GBP).`
  - prediction: `Falkland pound (FKP)`
  - reference: `The official Falklands currency is the Falkland pound (FKP) whose value is set equivalent to that of one British pound (GBP).`
- **id=100** conf=0.724
  - input: `In one year's time, an infected person may infect 10 to 15 close contacts.`
  - prediction: `10 to 15`
  - reference: `In one year's time, an infected person may infect 10 to 15 close contacts.`
- **id=127** conf=0.781
  - input: `Other subjects on the agenda in Bali include saving the world's remaining forests, and sharing technologies to help developing nations grow in less-polluting ways.`
  - prediction: `Saving the world's remaining forests`
  - reference: `Other subjects on the agenda in Bali include saving the world's remaining forests, and sharing technologies to help developing nations grow in less-polluting ways.`

### allenai_OLMo_2_0425_1B_Instruct_mt_est (task=mt, lang=est)

- **id=674** conf=0.876
  - input: `Aju patoloogia ja käitumise vaheline seos toetab teadlaste uuringuid.`
  - prediction: `Aju patoloogia ja käitumise vaheline seos toetab teadlaste uuringuid.`
  - reference: `The correlation between brain pathology and behaviour supports scientists in their research.`
- **id=652** conf=0.807
  - input: `See on kuumerede all õhem ja mägismaa all paksem.`
  - prediction: `See on kuumerede all õhem ja mägismaa all paksem.`
  - reference: `It is thinner under the maria and thicker under the highlands.`

### allenai_OLMo_2_0425_1B_Instruct_mt_kin (task=mt, lang=kin)

- **id=467** conf=0.804
  - input: `Ikimenyetso "agaheto ko hejuru " gasa na V na "agaheto ko hasi " nk’icyuma gifatisha impapuro cyangwa kare idafite uruhande rwayo rwo hasi.`
  - prediction: `The translation of the Kinyarwanda text into English is:

"Ikemenyetso 'agaheto ko hejuru 'gasana na V na 'agaheto ko hasi' nk'icyuma gifatisha impapuro cyangwa kare idafite uruhanje rwayo rwo hasi."`
  - reference: `The "up bow" mark looks like a V and the "down bow mark" like a staple or a square missing its bottom side.`
- **id=150** conf=0.847
  - input: `Umuryango w’ubuvuzi Mangola, Abaganga batagira umupaka n’umuryango wita ku buzima ku isi bavuga ko ari cyo cyorezo gikomeye cyanditswe muri iki gihugu.`
  - prediction: `The translation of the Kinyarwanda text into English is:

"Umuryango w'ubuvuzi Mangola, Abaganga batagira umupaka n'umuryango wita ku buzima ku isi bavuga ko ari cyo cyorezo gikomeye cyanditswe muri i`
  - reference: `The medical charity Mangola, Medecines Sans Frontieres and the World Health Organisation say it is the worst outbreak recorded in the country.`
- **id=381** conf=0.928
  - input: `Mosasarusi yari inyamanswa y’inkazi yo mu gihe cyayo, bityo nta kintu yatinyaga uretse izindi mosasarusi.`
  - prediction: `Mosasarusi yari inyamanswa y’inkazi yo mu gihe cyayo, bityo nta kintu yatinyaga uretse izindi mosasarusi.`
  - reference: `Mosasaurus was the apex predator of its time, so it feared nothing, except other mosasaurs.`
- **id=756** conf=0.880
  - input: `Amapawundi y’u Bwongereza muri rusange azemerwa aho ari ho hose muri ibyo birwa. Muri Stanley, amakarita yo kwishyuriraho, amayero n’amadolari ya Leta Zunze Ubumwe za Amerika akenshi aremerwa.`
  - prediction: `The translation of the Kinyarwanda text into English is:

Amapawundi y'u Bwongereza muri rusange azemerwa aho ari ho hose muri ibyo birwa. Muri Stanley, amakarita yo kwishyuriraho, amayero n'amadolari`
  - reference: `British pounds will generally be accepted anywhere in the islands and within Stanley credit cards and United States dollars are also often accepted.`
- **id=561** conf=0.857
  - input: `Mu by’ukuri, imitende ikoze mu biti yasimbujwe imitende y’ibyuma. Mu mwaka wa 1767, imihanda ya mbere ya gari ya moshi y’ibyuma gusa yaratangijwe.`
  - prediction: `The translation of the Kinyarwanda text into English is:

"Mu by'ukuri, imitende ikoze mu biti yasimbujwe imitende yibyuma. Mu mwaka wa 1767, imihanda ya mbere ya gari ya moshi yibyuma gusa yaratangij`
  - reference: `Eventually, wooden wheels were replaced by iron wheels. In 1767, the first full-iron rails were introduced.`

### google_gemma_2_2b_it_mc_azj (task=mc, lang=azj)

- **id=0** conf=0.902
  - input: `Armand Versaçenin sözlərinə görə, camaat havaya reaksiya verməyə başlamazdan əvvəl nə baş verdi?`
  - prediction: `D`
  - reference: `A`
- **id=1** conf=0.996
  - input: `Eston dili nəyin təsirinə məruz qaldı?`
  - prediction: `C`
  - reference: `B`
- **id=2** conf=0.992
  - input: `Mətnə əsasən hansı yer Hind Vadisi Mədəniyyəti ilə əlaqələndirilməyib?`
  - prediction: `D`
  - reference: `C`
- **id=4** conf=0.914
  - input: `Atışmanın baş verdiyi hadisə ilə bağlı hansı məlumat doğrudur?`
  - prediction: `D`
  - reference: `A`
- **id=5** conf=0.994
  - input: `Mətnə əsasən, əgər xarici ölkədə işləyib, başqa yerdə yaşayırsınızsa, gəlir vergisini harada ödəyirsiniz?`
  - prediction: `C`
  - reference: `A`

### google_gemma_2_2b_it_mc_eng (task=mc, lang=eng)

- **id=0** conf=0.883
  - input: `According to Armand Versace’s account, what occurred directly before the crowd began to react to the weather?`
  - prediction: `C`
  - reference: `A`
- **id=2** conf=0.987
  - input: `According to the passage, which location is not associated with the Indus Valley Civilization?`
  - prediction: `B`
  - reference: `C`
- **id=5** conf=0.986
  - input: `According to the passage, if you’re working overseas but based somewhere else, where will you likely be filing your income taxes?`
  - prediction: `C`
  - reference: `A`
- **id=8** conf=0.993
  - input: `Which of the following is not one of Hitoshi Saito’s accolades?`
  - prediction: `D`
  - reference: `A`
- **id=9** conf=0.737
  - input: `According to the passage, what quality of the Giza pyramids wasn’t likely to be marveled at by the New Kingdom Egyptians?`
  - prediction: `C`
  - reference: `B`

### google_gemma_2_2b_it_mc_est (task=mc, lang=est)

- **id=3** conf=0.994
  - input: `Kes lõi Washington Capitalsi võiduvärava mängus Atlanta Thrashersi vastu?`
  - prediction: `D`
  - reference: `A`
- **id=6** conf=0.995
  - input: `Mis on selle lõigu kohaselt saidilt kustutatud?`
  - prediction: `B`
  - reference: `A`
- **id=7** conf=0.751
  - input: `Milline keeleprogramm ei kuulu kolme uue Naked Newsi saate hulka?`
  - prediction: `A`
  - reference: `C`
- **id=9** conf=0.783
  - input: `Millist veendumust Roberts hoidus kinnitamast?`
  - prediction: `D`
  - reference: `C`
- **id=13** conf=0.955
  - input: `Mida põhjustas selle lõigu kohaselt maavärin?`
  - prediction: `D`
  - reference: `A`

### google_gemma_2_2b_it_mc_kin (task=mc, lang=kin)

- **id=1** conf=0.930
  - input: `Ururimi rusanzwe rw’Ikinya Esitoniya rwagizweho ingaruka n’iki?`
  - prediction: `A`
  - reference: `B`
- **id=2** conf=0.951
  - input: `Hakurikijwe inyandiko, ni he hadafitanye isano n’Iterambere ry’Ikibaya cya Indus?`
  - prediction: `B`
  - reference: `C`
- **id=3** conf=0.877
  - input: `Ubushobozi bw’agakoko bwo kuzingira inyuma amababa yako bwongera iki mu bikurikira?`
  - prediction: `D`
  - reference: `B`
- **id=4** conf=0.951
  - input: `Ni iyihe mvugo iri yo yerekeye icyabaye aho kurasa byabereye?`
  - prediction: `C`
  - reference: `A`
- **id=5** conf=0.929
  - input: `Hashingiwe kuri iki gika, niba ukorera mu mahanga ariko ukaba ubarizwa ahandi hantu, ni hehe watanga imisoro yawe?`
  - prediction: `C`
  - reference: `A`

### google_gemma_2_2b_it_mt_azj (task=mt, lang=azj)

- **id=125** conf=0.715
  - input: `Hadisə yerinin yaxınlığında yerləşən qarajda işləyən adamın sözlərinə görə: "Yolu keçmək üçün gözləyən uşaqlar qışqırıb ağlaşırdılar".`
  - prediction: `Children were crying and whining as they waited for the road.`
  - reference: `A person working in a garage near where the accident occurred said: "There were children waiting to cross the road and they were all screaming and crying."`
- **id=886** conf=0.806
  - input: `Təhlükəsizlik yoxlaması məntəqələrində aparılan axtarışlar 11 sentyabr 2001-ci il tarixindən sonrakı dövrdə daha da bezdirici olmağa başladı.`
  - prediction: `Searches in detention facilities began to intensify after 11 September 2001.`
  - reference: `Searches at security checkpoints have also become far more intrusive in the post-September 11, 2001 era.`
- **id=143** conf=0.736
  - input: `Vida zamanı gözyaşlarına boğulan Uinfri açıq şəkildə pərəstişkarlarına geri qayıdacağını söylədi.`
  - prediction: `Uinfri will return to his customers in a public manner.`
  - reference: `Although Winfrey was tearful in her farewell, she made it clear to her fans she will be back.`

### google_gemma_2_2b_it_mt_kin (task=mt, lang=kin)

- **id=98** conf=0.920
  - input: `Ubwo yari mu kiganiro avuga kuri ubwo buryo bushya yaravuze ko “buteye ikibazo cyane kandi buraburira kubera umubare w’abahitanwa nabwo."`
  - prediction: `The problem is that the problem is that the problem is that the problem is that the problem is that the problem is that the problem is that the problem is that the problem is that the problem is that `
  - reference: `In an interview, he said the new variant was "very highly troubling and alarming because of the very high fatality rate."`

### google_gemma_2_2b_it_topic_azj (task=topic, lang=azj)

- **id=0** conf=0.994
  - input: `Şounun hər bir bölümünün həsr edildiyi xüsusi bir kitabdan götürülmüş mövzu daha sonra bir çox hekayə fonunda tədqiq olunacaqdı.`
  - prediction: `A`
  - reference: `F`
- **id=5** conf=0.792
  - input: `Kanyon məşğuliyyəti (yaxud da kanyon gəzintisi) suyu qurumuş, yaxud da su olan bir kanyona enməkdir.`
  - prediction: `G`
  - reference: `D`
- **id=7** conf=0.980
  - input: `Bir il əvvəl, evlənmiş bir cütlüyün evliliyinin birinci ildönümünü təbrik etmək üçün şənlikdə minimum 100 nəfər insan var idi.`
  - prediction: `C`
  - reference: `F`
- **id=12** conf=0.985
  - input: `Turnirlər və polo oyunlarına haradan bilet alına biləcəyi haqqında öyrənmək istəsəniz, Asociacion Argentina de Polo-ya baxın.`
  - prediction: `F`
  - reference: `D`
- **id=13** conf=0.783
  - input: `Uşaqları ilə birlikdə gələn ailələrə çox az təsadüf edilir, amma bəzi mehmanxanalar onlar üçün xüsusi otaqlar ayırır.`
  - prediction: `G`
  - reference: `B`

### google_gemma_2_2b_it_topic_eng (task=topic, lang=eng)

- **id=6** conf=0.999
  - input: `Boomerang throwing is a popular skill that many tourists want to acquire.`
  - prediction: `F`
  - reference: `B`
- **id=11** conf=0.924
  - input: `Prides are made up of one to three related adult males, along with as many as thirty females and cubs.`
  - prediction: `D`
  - reference: `A`
- **id=14** conf=1.000
  - input: `This will allow players to control actions and movements in video games by moving the device through the air.`
  - prediction: `A`
  - reference: `F`
- **id=16** conf=0.997
  - input: `When the fighting ceased after the wounded were transported to the hospital, about 40 of the other remaining inmates stayed in the yard and refused to return to their cells.`
  - prediction: `C`
  - reference: `E`
- **id=22** conf=0.998
  - input: `South Shetland Islands, discovered in 1819, are claimed by several nations and have the most bases, with sixteen active in 2020.`
  - prediction: `A`
  - reference: `G`

### google_gemma_2_2b_it_topic_est (task=topic, lang=est)

- **id=0** conf=0.997
  - input: `Saate iga osa keskendus konkreetses raamatus olevale teemale ja käsitles seda teemat mitmes loos.`
  - prediction: `A`
  - reference: `F`
- **id=14** conf=0.999
  - input: `See võimaldab mängijatel juhtida videomängudes tegevusi ja liigutusi, liigutades seadet läbi õhu.`
  - prediction: `A`
  - reference: `F`
- **id=20** conf=0.870
  - input: `Lumetormi ajal võib lühikese aja jooksul piisavalt lund sadada, et kinni jääda.`
  - prediction: `A`
  - reference: `B`
- **id=26** conf=0.997
  - input: `Nadali rekord kanadalase vastu on 7–2.`
  - prediction: `C`
  - reference: `D`
- **id=27** conf=0.993
  - input: `On palju asju, mida arvesse võtta enne kuhugile reisimist ja reisimise ajal.`
  - prediction: `F`
  - reference: `B`

### google_gemma_2_2b_it_topic_kin (task=topic, lang=kin)

- **id=5** conf=0.703
  - input: `Siporo yo kugendera mu mazi ( cyangwa:kugenda munsi y’amazi) igendanye no kujya mu ndiba y’umugezi, ushobora kuba ukamye cyangwa se wuzuye amazi.`
  - prediction: `E`
  - reference: `D`
- **id=11** conf=0.975
  - input: `Imikumbi y’intare iba igizwe n’intare imwe kugeza kuri eshatu z’ingabo zifitanye isano, hamwe n’ingore n’utwana bigera kuri mirongo itatu.`
  - prediction: `C`
  - reference: `A`
- **id=13** conf=0.712
  - input: `Imiryango ifite abana ntikunze kuhaboneka, ariko hoteli zihabemerera ibyumba byihariye.`
  - prediction: `F`
  - reference: `B`
- **id=18** conf=0.815
  - input: `Igisasu cyiyasa gikoreshwa n’ihame ko gifata ingufu kugira ngo gihuze intimatima na za poroto na netoro nyinshi.`
  - prediction: `E`
  - reference: `A`
- **id=34** conf=0.938
  - input: `Uru rugendo ntabwo ari rwo mahitamo rukumbi niba ushaka gukwepa Amajyepfo ya Pasifika n’inkombe y’uburengerazuba y’Amerika y’Epfo. (reba munsi)`
  - prediction: `C`
  - reference: `B`

### meta_llama_Llama_3_2_1B_Instruct_mt_azj (task=mt, lang=azj)

- **id=239** conf=0.847
  - input: `Cankarlo Fizikella startdan bir qədər sonra avtomobilinin idarəetməsini itirir və yarışı dayandırmalı olur.`
  - prediction: `Cankarlo Fizikella startdan bir qədər sonra avtomobilinin idarətəsini itirir və yarışı dayandırmalı.`
  - reference: `Giancarlo Fisichella lost control of his car and ended the race very soon after the start.`
- **id=297** conf=0.881
  - input: `Dünən doqquz üzvdən ibarət yeni Müvəqqəti Seçki Şurası (MSŞ) qarşısında Martellinin and içmə mərasimi baş tutdu.`
  - prediction: `Dünən doqquz üzvdən ibarət yeni Müvəqqəti Seçki Şurası (MSŞ) qarşısında Martellinin and içmə mərasimi baş tutdu.`
  - reference: `Martelly swore in a new Provisional Electoral Council (CEP) of nine members yesterday.`
- **id=7** conf=0.759
  - input: `Siminoff, 2013-cü ildə işlərə başlamaq üçün şou panelinin maliyyələşdirilməsini rədd etdiyi "Shark Tank" şou proqramına çıxmasından sonra satışların artdığını dedi.`
  - prediction: `Siminoff, 2013-cü ildə işlərə başlamaq üçün şou panelinin maliyyələşdirilməsini rədd etdiyi "Shark Tank" şou proqramına çıxdan sonra satışların artığını dedi.`
  - reference: `Siminoff said sales boosted after his 2013 appearance in a Shark Tank episode where the show panel declined funding the startup.`

### meta_llama_Llama_3_2_1B_Instruct_mt_eng (task=mt, lang=eng)

- **id=754** conf=0.747
  - input: `The official Falklands currency is the Falkland pound (FKP) whose value is set equivalent to that of one British pound (GBP).`
  - prediction: `Falkland pound`
  - reference: `The official Falklands currency is the Falkland pound (FKP) whose value is set equivalent to that of one British pound (GBP).`

### meta_llama_Llama_3_2_1B_Instruct_mt_est (task=mt, lang=est)

- **id=51** conf=0.908
  - input: `See hoiatab, et keegi ei saa garanteerida, et mis tahes toimingud Iraagis peatavad sektidevahelise sõjapidamise, kasvava vägivalla või kaose poole suundumise.`
  - prediction: `See hoiatab, et keegi ei saa garanteerida, et mis tahes toimingud Iraagis peatavad sektidevahelise sõjapidamise, kasvava vägivalla või kaose poole suundumise.`
  - reference: `It warns No one can guarantee that any course of action in Iraq at this point will stop sectarian warfare, growing violence, or a slide toward chaos.`

### meta_llama_Llama_3_2_1B_Instruct_mt_kin (task=mt, lang=kin)

- **id=501** conf=0.826
  - input: `Ibintu biranga umuco muto nk’itandukanye bishobora kuba indimi, ubwiza, idini, politiki, igitsina, icyerekezo cy’isi, cyangwa uruhurirane rw’impamvu.`
  - prediction: `Ibintu biranga umuco muto nk’itandukanye bishobora kuba indimi, ubwiza, idini, politiki, igitsina, icyerekezo cy’isi, cyangwa uruhurirane rw’impamvu.`
  - reference: `The qualities that determine a subculture as distinct may be linguistic, aesthetic, religious, political, sexual, geographical, or a combination of factors.`
- **id=147** conf=0.796
  - input: `Ihuriro ry’amashyaka ndetse n’ingabo za Afhaganistan bimukiye muri kariya gace kugira ngo barinde aho hantu kandi n’ihuriro ry’indege zoherejwe gufasha.`
  - prediction: `Afghanistan's foreign minister is a man of the people, who is a hero of the people, who is a hero of the people, who is a hero of the people, who is a hero of the people, who is a hero of the people, `
  - reference: `Coalition and Afghan troops moved into the area to secure the site and other coalition aircraft have been sent to assist.`
- **id=253** conf=0.760
  - input: `Igisasu kimwe cyaturikiye iruhande rw’ibiro bya guverineri mukuru.`
  - prediction: `Igisasu kimwe cyaturikiye iruhande rw’ibiro bya guverineri mukuru.`
  - reference: `One bomb exploded outside the governor general's office.`
- **id=756** conf=0.922
  - input: `Amapawundi y’u Bwongereza muri rusange azemerwa aho ari ho hose muri ibyo birwa. Muri Stanley, amakarita yo kwishyuriraho, amayero n’amadolari ya Leta Zunze Ubumwe za Amerika akenshi aremerwa.`
  - prediction: `Amapawundi y’u Bwongereza muri rusange azemerwa aho ari ho hose muri ibyo birwa. Muri Stanley, amakarita yo kwishyuriraho, amayero n’amadolari ya Leta Zunze Ubumwe za Amerika akenshi aremerwa.`
  - reference: `British pounds will generally be accepted anywhere in the islands and within Stanley credit cards and United States dollars are also often accepted.`
- **id=192** conf=0.920
  - input: `Ibisubizo bimaze kwinjira, Gingrich yashimye Santorum, ariko agira amagambo akomeye kuri Romney, kuko yamamaje ibintu bitaribyo kuri Gingrich muri Iowa.`
  - prediction: `Ibisubizo bimaze kwinjira, Gingrich yashimye Santorum, ariko agira amagambo akomeye kuri Romney, kuko yamamaje ibintu bitaribyo kuri Gingrich muri Iowa.`
  - reference: `After the results came in, Gingrich lauded Santorum, but had tough words for Romney, on whose behalf negative campaign advertisements were aired in Iowa against Gingrich.`
