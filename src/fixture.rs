//! An original, deterministic multilingual support retrieval stress test.
//!
//! This generator only emits text and qrels. Embedding it is a separate step.
use serde::{Deserialize, Serialize};

mod adversarial;
mod manuals;
pub use adversarial::generate as generate_adversarial;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct Fixture {
    pub docs: Vec<Doc>,
    pub cases: Vec<Case>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct Doc {
    pub id: String,
    pub kb: String,
    pub source: String,
    pub split: String,
    pub text: String,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct Case {
    pub id: String,
    pub kb: String,
    pub source: String,
    pub topic: String,
    pub split: String,
    pub conversation: String,
    pub pair: Option<String>,
    pub language: String,
    pub slice: String,
    pub query: String,
    pub history: Vec<Turn>,
    pub gold: Vec<String>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct Turn {
    pub text: String,
    pub role: String,
    pub order: u64,
    pub corrects: Option<u64>,
}

type Localized = [&'static str; 3];

struct Manual {
    kb: &'static str,
    split: &'static str,
    product: &'static str,
    editions: [&'static str; 2],
    title: &'static str,
    task: Localized,
    steps: [&'static str; 2],
    near_title: &'static str,
    near_steps: [&'static str; 2],
    standalone_title: &'static str,
    standalone: Localized,
    standalone_steps: &'static str,
}

const LANGUAGES: [&str; 3] = ["en", "hi", "hinglish"];
const SLICES: [&str; 5] = [
    "ellipsis",
    "assistant_distractor",
    "old_topic_return",
    "explicit_correction",
    "latest_topic_switch",
];

// Each bank is partition-specific. Avoid an exact scaffold duplicate across splits.
struct Bank {
    menus: [Localized; 5],
    introduce: Localized,
    receipt: Localized,
    distractor: Localized,
    detour: Localized,
    drop_detour: Localized,
    mistaken: Localized,
    correction: Localized,
    stale: Localized,
    switched: Localized,
    separate: Localized,
}

const TRAIN: Bank = Bank {
    menus: [
        ["Where do I do that?", "यह कहाँ से करूँ?", "Ye kahan se karun?"],
        [
            "Which page should I open?",
            "कौन-सा पेज खोलूँ?",
            "Kaunsa page kholun?",
        ],
        [
            "Back to the first issue, which screen should I use?",
            "पहली दिक्कत पर लौटें, कौन-सी स्क्रीन खोलूँ?",
            "Pehle wale issue pe wapas, kaunsi screen kholun?",
        ],
        [
            "What are the right steps now?",
            "अब सही तरीका क्या है?",
            "Ab sahi steps kya hain?",
        ],
        [
            "How do I do it there?",
            "वहाँ यह कैसे करूँ?",
            "Wahan ye kaise karun?",
        ],
    ],
    introduce: [
        "This is on {edition}. {task}",
        "मेरे पास {edition} है। {task}",
        "Mere paas {edition} hai. {task}",
    ],
    receipt: [
        "I can help locate the setting.",
        "मैं सेटिंग ढूँढ़ने में मदद कर सकता हूँ।",
        "Setting dhoondhne mein help kar sakta hoon.",
    ],
    distractor: [
        "A different ticket was about {edition}. For yours, are you looking for the navigation?",
        "एक अलग टिकट {edition} का था। अपने वाले में आप मेनू का रास्ता पूछ रहे हैं?",
        "Ek alag ticket {edition} ka tha. Apne wale mein menu ka path chahiye?",
    ],
    detour: [
        "Quick detour. A teammate on {edition} asked me the same question.",
        "बीच में एक सवाल। {edition} वाले साथी ने यही पूछा था।",
        "Beech mein ek cheez. {edition} wale teammate ne bhi ye poocha tha.",
    ],
    drop_detour: [
        "I can park that side question; it isn't blocking the first issue.",
        "उस अलग सवाल को बाद के लिए रख सकते हैं, पहली दिक्कत उससे जुड़ी नहीं है।",
        "Side wala sawaal baad mein dekh sakte hain, pehla issue usse related nahin.",
    ],
    mistaken: [
        "My note says {edition}. {task}",
        "मेरे नोट में {edition} लिखा है। {task}",
        "Mere note mein {edition} likha hai. {task}",
    ],
    correction: [
        "Same task, but I checked the label. It's {edition}, not what I wrote before.",
        "काम वही है, पर लेबल पर {edition} लिखा है। पहले वाला नाम गलत था।",
        "Kaam wahi hai, label check kiya. {edition} hai, pehle wala naam galat tha.",
    ],
    stale: [
        "Our earlier reference was {edition}. I haven't changed that note yet.",
        "पहले वाले नोट में {edition} है। उसे अभी बदला नहीं है।",
        "Purane note mein {edition} hai. Abhi usko update nahin kiya.",
    ],
    switched: [
        "Leave that case for later. I now need to do it in {edition}. {task}",
        "वह केस बाद में देखेंगे। अब {edition} पर करना है। {task}",
        "Woh case baad mein. Abhi {edition} mein karna hai. {task}",
    ],
    separate: [
        "Separate question. {standalone}",
        "एक अलग सवाल है। {standalone}",
        "Alag sawaal hai. {standalone}",
    ],
};

const DEV: Bank = Bank {
    menus: [
        ["How do I reach that setting?", "उस सेटिंग तक कैसे पहुँचूँ?", "Us setting tak kaise jaun?"],
        ["Could you point me to the control?", "उसका बटन कहाँ मिलेगा?", "Uska control kidhar milega?"],
        ["Returning to my original request, what's the procedure?", "अपने शुरू के सवाल पर वापस आते हैं, तरीका बताइए।", "Original request pe lautte hain, process kya hai?"],
        ["Which instructions apply after that change?", "इस बदलाव के बाद कौन-से निर्देश लागू हैं?", "Is change ke baad kaun se instructions lagenge?"],
        ["How should I proceed on this one?", "अब इस वाले में क्या करूँ?", "Ab is wale pe kaise proceed karun?"],
    ],
    introduce: ["I'm working in {edition} today. {task}", "आज मैं {edition} इस्तेमाल कर रहा हूँ। {task}", "Aaj {edition} use kar raha hoon. {task}"],
    receipt: ["Let's work out the path from the home screen.", "होम स्क्रीन से रास्ता देखते हैं।", "Home screen se path dekhte hain."],
    distractor: ["In an older thread we covered {edition}. Shall I give the path for the request you just raised?", "एक पुराने थ्रेड में {edition} की बात हुई थी। अभी वाले सवाल के लिए रास्ता बताऊँ?", "Ek old thread mein {edition} cover kiya tha. Abhi wale ka path bataun?"],
    detour: ["Hold on: I was also asked to look at {edition}. Same operation, different case.", "रुकिए, {edition} का एक और केस भी है। काम वही है, केस अलग।", "Ruko, {edition} ka ek aur case bhi hai. Operation same, case alag."],
    drop_detour: ["We don't need to resolve that second request in this ticket.", "इस टिकट में दूसरा अनुरोध सुलझाना ज़रूरी नहीं।", "Is ticket mein doosri request solve karne ki zaroorat nahin."],
    mistaken: ["From the asset list, I think it's {edition}. {task}", "एसेट सूची देखकर लगा कि यह {edition} है। {task}", "Asset list se lag raha hai ye {edition} hai. {task}"],
    correction: ["Correction after checking the device: {edition}. The request itself is unchanged.", "डिवाइस देखकर सुधार: यह {edition} है। अनुरोध वही है।", "Device check kiya: actually {edition} hai. Request same hai."],
    stale: ["I still have the asset list with {edition} on it.", "मेरे पास अभी भी वही एसेट सूची है जिसमें {edition} है।", "Mere paas abhi bhi {edition} wali asset list hai."],
    switched: ["Can we take the other request first? That one is for {edition}. {task}", "पहले दूसरा अनुरोध ले सकते हैं? वह {edition} का है। {task}", "Doosri request pehle le sakte hain? Woh {edition} ke liye hai. {task}"],
    separate: ["New request for the same team. {standalone}", "उसी टीम के लिए नया सवाल है। {standalone}", "Same team ke liye nayi request. {standalone}"],
};

const TEST: Bank = Bank {
    menus: [
        ["Can you show me the menu path?", "मेनू में कहाँ जाना होगा?", "Menu mein kidhar jana hoga?"],
        ["What do I click from here?", "यहाँ से किस पर क्लिक करूँ?", "Yahan se kis pe click karun?"],
        ["Never mind the second item. Where was the first setting?", "दूसरी बात छोड़िए। पहली सेटिंग कहाँ थी?", "Doosri baat chhodo. Pehli setting kidhar thi?"],
        ["Where should I make that change, then?", "तो अब वह बदलाव कहाँ से करूँ?", "Toh ab woh change kahan se karun?"],
        ["Can you give me the path for the new request?", "नए अनुरोध के लिए रास्ता बता देंगे?", "Nayi request ke liye path bata doge?"],
    ],
    introduce: ["The screen I'm looking at says {edition}. {task}", "मेरी स्क्रीन पर {edition} दिख रहा है। {task}", "Meri screen par {edition} dikh raha hai. {task}"],
    receipt: ["There should be a specific menu for that job.", "उस काम का अलग मेनू होना चाहिए।", "Us kaam ka alag menu hoga."],
    distractor: ["Before this call I had a page open for {edition}, which is a different case. I can look up yours.", "इस कॉल से पहले {edition} का पेज खुला था, पर वह दूसरा केस है। आपका वाला देखता हूँ।", "Is call se pehle {edition} ka page khula tha, par woh doosra case hai. Aapka wala dekhta hoon."],
    detour: ["One unrelated call just came in from a {edition} site. They need to do this too.", "अभी एक अलग कॉल {edition} वाली साइट से आया। उन्हें भी यही करना है।", "Abhi ek unrelated call {edition} wali site se aaya. Unko bhi yahi karna hai."],
    drop_detour: ["We can route that second call to the other queue.", "उस दूसरी कॉल को अलग कतार में भेज सकते हैं।", "Woh doosri call ko alag queue mein bhej sakte hain."],
    mistaken: ["Dispatch put {edition} in this ticket. {task}", "डिस्पैच ने टिकट में {edition} लिखा है। {task}", "Dispatch ne ticket mein {edition} likha hai. {task}"],
    correction: ["The label in front of me says {edition}; dispatch got the edition wrong. Same operation.", "सामने वाले लेबल पर {edition} है। टिकट में संस्करण गलत है, काम वही है।", "Saamne label par {edition} hai. Ticket mein edition galat hai, kaam wahi hai."],
    stale: ["The ticket still reads {edition} while the update is pending.", "अपडेट होने तक टिकट में अभी भी {edition} दिख रहा है।", "Update pending hai, ticket mein abhi bhi {edition} dikh raha hai."],
    switched: ["Pause this one. The urgent request is on {edition} now. {task}", "इसे अभी रोकिए। ज़रूरी अनुरोध अब {edition} के लिए है। {task}", "Ye abhi hold karo. Urgent request ab {edition} par hai. {task}"],
    separate: ["I've moved on to a completely separate issue. {standalone}", "अब एक बिल्कुल अलग समस्या है। {standalone}", "Ab bilkul alag issue pe aa gaya hoon. {standalone}"],
};

fn doc_id(m: &Manual, suffix: &str) -> String {
    format!("{}:{suffix}", m.kb)
}

fn index_id(m: &Manual) -> String {
    format!("support-{}", m.split)
}

fn render(text: &str, edition: &str, task: &str, standalone: &str) -> String {
    text.replace("{edition}", edition)
        .replace("{task}", task)
        .replace("{standalone}", standalone)
}

fn history_turn(role: &str, order: u64, text: String, corrects: Option<u64>) -> Turn {
    Turn {
        text,
        role: role.into(),
        order,
        corrects,
    }
}

fn docs(fixture: &mut Fixture, m: &Manual) {
    for (index, key, near_key) in [(0, "left", "near-left"), (1, "right", "near-right")] {
        for (key, title, steps) in [
            (key, m.title, m.steps[index]),
            (near_key, m.near_title, m.near_steps[index]),
        ] {
            fixture.docs.push(Doc {
                id: doc_id(m, key),
                kb: index_id(m),
                source: m.kb.into(),
                split: m.split.into(),
                text: format!("{} | {title}. {steps}", m.editions[index]),
            });
        }
    }
    fixture.docs.push(Doc {
        id: doc_id(m, "standalone"),
        kb: index_id(m),
        source: m.kb.into(),
        split: m.split.into(),
        text: format!(
            "{} | {}. {}",
            m.product, m.standalone_title, m.standalone_steps
        ),
    });
}

fn case(m: &Manual, lang: &str, slice: &str, variant: &str) -> Case {
    let id = format!("{}:{lang}:{slice}:{variant}", m.kb);
    Case {
        conversation: id.clone(),
        id,
        kb: index_id(m),
        source: m.kb.into(),
        topic: format!(
            "{}:{}",
            m.kb,
            if slice.starts_with("standalone") {
                "single"
            } else {
                "paired"
            }
        ),
        split: m.split.into(),
        pair: None,
        language: lang.into(),
        slice: slice.into(),
        query: String::new(),
        history: Vec::new(),
        gold: Vec::new(),
    }
}

fn cases(fixture: &mut Fixture, m: &Manual, bank: &Bank) {
    for (i, lang) in LANGUAGES.into_iter().enumerate() {
        let task = m.task[i];
        let single = m.standalone[i];
        let text = |phrase: Localized, edition: &str| render(phrase[i], edition, task, single);
        let user = |order, txt| history_turn("user", order, txt, None);
        let assistant = |order, txt| history_turn("assistant", order, txt, None);
        for (slice_index, slice) in SLICES.into_iter().enumerate() {
            for (index, suffix) in [(0, "left"), (1, "right")] {
                let target = m.editions[index];
                let other = m.editions[1 - index];
                let mut item = case(m, lang, slice, suffix);
                item.pair = Some(format!("{}:{lang}:{slice}", m.kb));
                item.query = bank.menus[slice_index][i].into();
                item.history = match slice {
                    "ellipsis" => vec![
                        user(1, text(bank.introduce, target)),
                        assistant(2, text(bank.receipt, target)),
                    ],
                    "assistant_distractor" => vec![
                        user(1, text(bank.introduce, target)),
                        assistant(2, text(bank.distractor, other)),
                    ],
                    "old_topic_return" => vec![
                        user(1, text(bank.introduce, target)),
                        assistant(2, text(bank.receipt, target)),
                        user(3, text(bank.detour, other)),
                        assistant(4, text(bank.drop_detour, other)),
                    ],
                    "explicit_correction" => vec![
                        user(1, text(bank.mistaken, other)),
                        assistant(2, text(bank.receipt, other)),
                        history_turn("user", 3, text(bank.correction, target), Some(1)),
                        assistant(4, text(bank.stale, other)),
                    ],
                    "latest_topic_switch" => vec![
                        user(1, text(bank.introduce, other)),
                        assistant(2, text(bank.receipt, other)),
                        user(3, text(bank.switched, target)),
                    ],
                    _ => unreachable!("unsupported fixture slice"),
                };
                item.gold = vec![doc_id(m, suffix)];
                fixture.cases.push(item);
            }
        }
        for (slice, stale) in [("standalone_empty", false), ("standalone_stale", true)] {
            let mut item = case(m, lang, slice, "control");
            item.query = if stale {
                text(bank.separate, m.product)
            } else {
                single.into()
            };
            if stale {
                let edition = m.editions[i % m.editions.len()];
                item.history = vec![
                    user(1, text(bank.introduce, edition)),
                    assistant(2, text(bank.receipt, edition)),
                ];
            }
            item.gold = vec![doc_id(m, "standalone")];
            fixture.cases.push(item);
        }
    }
}

/// Generate the committed fixture without external datasets, models or randomness.
pub fn generate() -> Fixture {
    let mut fixture = Fixture {
        docs: Vec::new(),
        cases: Vec::new(),
    };
    for manual in manuals::MANUALS {
        docs(&mut fixture, manual);
        let bank = match manual.split {
            "train" => &TRAIN,
            "dev" => &DEV,
            "test" => &TEST,
            _ => unreachable!("unsupported fixture split"),
        };
        cases(&mut fixture, manual, bank);
    }
    fixture
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use super::*;

    #[test]
    fn deterministic_fixture_and_partition_integrity() {
        let fixture = generate();
        assert_eq!(fixture, generate());
        let mut kbs = BTreeMap::new();
        let mut sources = BTreeMap::new();
        let mut topics = BTreeMap::new();
        let mut docs = BTreeMap::new();
        let mut index_counts = BTreeMap::new();
        let mut manual_counts = BTreeMap::new();
        let mut doc_texts = BTreeSet::new();
        for doc in &fixture.docs {
            assert!(doc_texts.insert(&doc.text));
            assert!(docs.insert(&doc.id, doc).is_none());
            assert_eq!(kbs.entry(&doc.kb).or_insert(&doc.split), &&doc.split);
            assert_eq!(
                sources.entry(&doc.source).or_insert(&doc.split),
                &&doc.split
            );
            *index_counts.entry(doc.kb.as_str()).or_insert(0) += 1;
            *manual_counts.entry(doc.source.as_str()).or_insert(0) += 1;
        }
        assert_eq!(index_counts.len(), 3);
        assert!(index_counts.values().all(|count| *count > 10));
        assert!(manual_counts.values().all(|count| *count == 5));
        let mut cases = BTreeSet::new();
        let mut conversations = BTreeSet::new();
        let mut pairs = BTreeMap::<_, Vec<_>>::new();
        let mut slices = BTreeSet::new();
        let mut heldout_queries = BTreeMap::new();
        for case in &fixture.cases {
            assert!(cases.insert(&case.id));
            assert!(conversations.insert(&case.conversation));
            assert_eq!(
                topics.entry(&case.topic).or_insert(&case.split),
                &&case.split
            );
            assert_eq!(kbs.get(&case.kb), Some(&&case.split));
            assert_eq!(sources.get(&case.source), Some(&&case.split));
            assert_eq!(
                heldout_queries.entry(&case.query).or_insert(&case.split),
                &&case.split
            );
            assert!(LANGUAGES.contains(&case.language.as_str()));
            slices.insert(case.slice.as_str());
            assert_eq!(case.gold.len(), 1);
            let gold = docs[&case.gold[0]];
            assert_eq!(gold.split, case.split);
            assert_eq!(gold.kb, case.kb);
            assert_eq!(gold.source, case.source);
            let mut seen = BTreeSet::new();
            let mut previous = 0;
            for turn in &case.history {
                assert!(turn.order > previous);
                assert!(turn.role == "user" || turn.role == "assistant");
                if let Some(corrects) = turn.corrects {
                    assert!(seen.contains(&corrects));
                    assert_eq!(turn.role, "user");
                    assert_eq!(case.slice, "explicit_correction");
                }
                assert!(seen.insert(turn.order));
                assert!(!turn.text.contains('{'));
                previous = turn.order;
            }
            if let Some(pair) = &case.pair {
                pairs.entry(pair).or_default().push(case);
                assert!(!case.history.is_empty());
            } else if case.slice == "standalone_empty" {
                assert!(case.history.is_empty());
            } else {
                assert_eq!(case.slice, "standalone_stale");
                assert!(!case.history.is_empty());
            }
        }
        assert_eq!(slices.len(), SLICES.len() + 2);
        assert_eq!(
            pairs.len(),
            manuals::MANUALS.len() * LANGUAGES.len() * SLICES.len()
        );
        for pair in pairs.values() {
            assert_eq!(pair.len(), 2);
            let (a, b) = (&pair[0], &pair[1]);
            assert_eq!(a.query, b.query);
            assert_eq!(a.language, b.language);
            assert_eq!(a.slice, b.slice);
            assert_eq!(a.split, b.split);
            assert_eq!(a.kb, b.kb);
            assert_eq!(a.source, b.source);
            assert_ne!(a.history, b.history);
            assert_ne!(a.gold, b.gold);
        }
    }

    #[test]
    fn checked_fixture_matches_generator() {
        let checked: Fixture = serde_json::from_str(include_str!("../data/support.json"))
            .expect("valid checked fixture");
        assert_eq!(generate(), checked);
    }
}
