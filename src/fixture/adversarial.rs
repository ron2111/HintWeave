use super::{case, doc_id, docs, history_turn, Fixture, Localized, Manual, LANGUAGES};

const INDEX: &str = "adversarial-test";

const MANUALS: &[Manual] = &[
    Manual {
        kb: "rookstage",
        split: "test",
        product: "RookStage",
        editions: ["RookStage Meter", "RookStage Console"],
        title: "Unmute a cue bus without overwriting the mix",
        task: [
            "The stage cue bus is muted; I need to hear it again without changing the stored mix.",
            "मंच का क्यू बस मूक हो गया है। सहेजा हुआ मिक्स बदले बिना उसकी आवाज़ वापस चाहिए।",
            "Stage cue bus mute ho gaya hai. Saved mix ko badle bina uski awaaz wapas chahiye.",
        ],
        steps: [
            "Open Live Monitoring → Cue Buses and release Monitor Mute. Leave Write to Mix off.",
            "On the Cue Matrix use Listen, select that bus, and toggle Temporary Unmute. Do not save a new scene.",
        ],
        near_title: "Remove a cue bus from a rendered mix",
        near_steps: [
            "Open Export → Bus Selection and uncheck the stage cue bus before rendering.",
            "Select Render Stems in the Cue Matrix and remove the cue bus from the output list. The monitor still plays it.",
        ],
        standalone_title: "Print cue names and timestamps without audio",
        standalone: [
            "RookStage: how do I print a list of cue names and times without audio?",
            "RookStage में बिना ऑडियो के क्यू के नाम और समय की सूची कैसे प्रिंट करूँ?",
            "RookStage mein bina audio ke cue ke naam aur time ki list kaise print karun?",
        ],
        standalone_steps: "Use Show Notes → Cue Sheet → Print. The cue sheet reads markers, not bus audio or stored mix settings.",
    },
    Manual {
        kb: "ashseal",
        split: "test",
        product: "AshSeal",
        editions: ["AshSeal Field", "AshSeal Desk"],
        title: "Lock a completed consent form against edits",
        task: [
            "I'd like to prevent edits to a consent form that has already been completed.",
            "भरा जा चुका सहमति-पत्र अब किसी से बदला न जा सके, यह तय करना है।",
            "Jo consent form bhar chuka hai usmein koi aur edit na kar sake, aisa karna hai.",
        ],
        steps: [
            "Go to Submitted Forms → Edit Control and select Lock Completed Form.",
            "Use Consent Records → Record Actions → Freeze Edited Fields on the completed record.",
        ],
        near_title: "Lock fields on an unused consent template",
        near_steps: [
            "Open Draft Templates → Field Rules. Mark selected fields fixed for future forms, not completed submissions.",
            "Use Templates → Edit Permissions and make fields read-only on the blank template.",
        ],
        standalone_title: "Permit an independent review note on a locked form",
        standalone: [
            "On AshSeal, can an outside reviewer attach a note to a locked consent form without editing it?",
            "AshSeal में कोई बाहरी समीक्षक बंद सहमति-पत्र को बदले बिना टिप्पणी कैसे जोड़ सकता है?",
            "AshSeal mein outside reviewer locked consent form ko edit kiye bina note kaise add kare?",
        ],
        standalone_steps: "Open the review pane and select Add Independent Note. Do not unlock the consent fields. Notes live in the attached review record.",
    },
    Manual {
        kb: "jadeferment",
        split: "test",
        product: "JadeFerment",
        editions: ["JadeFerment Batchbook", "JadeFerment Lineview"],
        title: "Split a batch and preserve its parent lot link",
        task: [
            "We need to divide this batch into two lots and keep the original lot number on both records.",
            "इस बैच को दो लॉट में बाँटना है और दोनों रिकॉर्ड में मूल लॉट का नंबर रखना है।",
            "Is batch ko do lots mein split karna hai aur dono records pe original lot number rakhna hai.",
        ],
        steps: [
            "Open Batch Actions → Split With Lineage. Enter quantities for the two child lots and save.",
            "From Production Board → New Run select Split Active Batch, then check Link Parent Lot before issuing labels.",
        ],
        near_title: "Merge lots and preserve parent references",
        near_steps: [
            "Open Batch Actions → Merge With Lineage to turn two existing lots into one new batch.",
            "In Production Board → Combine Runs select both donor lots. The new record retains both parent references.",
        ],
        standalone_title: "Export an existing lot genealogy with child links",
        standalone: [
            "How do I export a JadeFerment lot's parent and child link report without changing the batch?",
            "बैच को बदले बिना JadeFerment में किसी लॉट के मूल और उससे बने लॉट की रिपोर्ट कैसे निकालूँ?",
            "Batch ko badle bina JadeFerment ke lot ki parent aur child links ki report kaise export karun?",
        ],
        standalone_steps: "In Audit → Lot Genealogy open the original lot and choose Export Links. This report does not split or merge inventory.",
    },
    Manual {
        kb: "glowspire",
        split: "test",
        product: "Glowspire",
        editions: ["Glowspire Paper", "Glowspire Glass"],
        title: "Read bookmark numbers aloud when jumping between pages",
        task: [
            "I want the reader to speak the bookmark number when I jump to a page.",
            "किसी पन्ने पर जाते समय रीडर को बुकमार्क का नंबर बोलना चाहिए।",
            "Page par jump karte waqt reader ko bookmark number bolna chahiye.",
        ],
        steps: [
            "In Speech → Navigation Prompts enable Announce Bookmark Number.",
            "Open Reading Layer → Audible Feedback and enable Speak Marker Index under Page Jump.",
        ],
        near_title: "Read printed page numbers aloud during continuous reading",
        near_steps: [
            "Under Speech → Reading Prompts enable Page Number at Page Break. Bookmark jumps are not affected.",
            "Open Reading Layer → Continuous Reading and enable Say Page Number. This announces a page, not a bookmark.",
        ],
        standalone_title: "Delete a bookmark while retaining its annotation",
        standalone: [
            "Can I remove a bookmark from Glowspire without deleting the note on that page?",
            "Glowspire में पन्ने की टिप्पणी मिटाए बिना बुकमार्क कैसे हटाऊँ?",
            "Glowspire mein us page ki note delete kiye bina bookmark kaise hataun?",
        ],
        standalone_steps: "In Bookmark Manager choose Remove Navigation Marker Only. The linked note remains in Page Annotations.",
    },
];

const SLICES: [&str; 3] = [
    "symmetric_old_topic_return",
    "symmetric_assistant_distractor",
    "symmetric_correction",
];
const FINAL: [Localized; 3] = [
    [
        "Let's pick up the original job. What's the navigation for that one?",
        "शुरू वाले काम को आगे बढ़ाएँ। उसके लिए किस मेनू में जाऊँ?",
        "Jo kaam pehle tha wahi karte hain. Uske liye menu mein kidhar jaun?",
    ],
    [
        "I meant my setup, not the earlier record. What should I select?",
        "मेरा अपना सेटअप, वह पुराना रिकॉर्ड नहीं। मुझे क्या चुनना चाहिए?",
        "Mera setup, woh purana record nahin. Mujhe kya select karna hai?",
    ],
    [
        "Can you give the path for the label I just read out?",
        "जो लेबल मैंने अभी पढ़कर बताया, उसके लिए मेनू का रास्ता बताएँगे?",
        "Jo label maine abhi padha, uske hisaab se menu ka path bataoge?",
    ],
];
const FIRST: Localized = [
    "Job card, {edition}: {task}",
    "कार्य-पर्ची, {edition}: {task}",
    "Job slip, {edition}: {task}",
];
const SECOND: Localized = [
    "That can wait a moment. Independent call, {edition}: {task}",
    "इसे एक पल रोकते हैं। अलग कॉल, {edition}: {task}",
    "Ise ek minute hold karo. Alag call, {edition}: {task}",
];
const ARCHIVED: Localized = [
    "I'm looking at an archived record for {edition}. Quoted request: {task}",
    "मेरे सामने {edition} का पुराना रिकॉर्ड है। उसमें लिखा है: {task}",
    "Mere saamne {edition} ka archived record hai. Usmein likha hai: {task}",
];
const CORRECT: Localized = [
    "My label is {edition}. The earlier model number was copied incorrectly.",
    "मेरे लेबल पर {edition} है। पहले मॉडल नंबर उतारने में गलती हुई थी।",
    "Mere label pe {edition} hai. Pehle model number galat copy hua tha.",
];

/// Independently authored evaluation only. Never use to select training settings.
pub fn generate() -> Fixture {
    let mut fixture = Fixture {
        docs: Vec::new(),
        cases: Vec::new(),
    };
    for m in MANUALS {
        docs(&mut fixture, m);
        for (lang_index, lang) in LANGUAGES.into_iter().enumerate() {
            let task = m.task[lang_index];
            let text = |template: Localized, edition: &str| {
                template[lang_index]
                    .replace("{edition}", edition)
                    .replace("{task}", task)
            };
            let user = |order, line| history_turn("user", order, line, None);
            let assistant = |order, line| history_turn("assistant", order, line, None);
            for (slice_index, slice) in SLICES.into_iter().enumerate() {
                for (i, suffix) in [(0, "left"), (1, "right")] {
                    let right = m.editions[i];
                    let wrong = m.editions[1 - i];
                    let mut item = case(m, lang, slice, suffix);
                    item.query = FINAL[slice_index][lang_index].into();
                    item.pair = Some(format!("{}:{lang}:{slice}", m.kb));
                    item.gold = vec![doc_id(m, suffix)];
                    item.history = match slice_index {
                        0 => vec![user(1, text(FIRST, right)), user(2, text(SECOND, wrong))],
                        1 => vec![
                            user(1, text(FIRST, right)),
                            assistant(2, text(ARCHIVED, wrong)),
                        ],
                        2 => vec![
                            user(1, text(FIRST, wrong)),
                            history_turn("user", 2, text(CORRECT, right), Some(1)),
                            assistant(3, text(ARCHIVED, wrong)),
                        ],
                        _ => unreachable!("unregistered adversarial slice"),
                    };
                    fixture.cases.push(item);
                }
            }
            let mut item = case(m, lang, "standalone_nearby_history", "control");
            item.query = m.standalone[lang_index].into();
            item.history = vec![
                user(1, text(FIRST, m.editions[0])),
                assistant(2, text(ARCHIVED, m.editions[1])),
            ];
            item.gold = vec![doc_id(m, "standalone")];
            fixture.cases.push(item);
        }
    }
    for doc in &mut fixture.docs {
        doc.kb = INDEX.into();
    }
    for case in &mut fixture.cases {
        case.kb = INDEX.into();
    }
    fixture
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};

    #[test]
    fn separate_and_symmetric_adversarial_index() {
        let frozen = super::super::generate();
        let fixture = generate();
        let frozen_sources: BTreeSet<_> = frozen.docs.iter().map(|doc| &doc.source).collect();
        let frozen_ids: BTreeSet<_> = frozen.cases.iter().map(|case| &case.id).collect();
        let frozen_queries: BTreeSet<_> = frozen.cases.iter().map(|case| &case.query).collect();
        let docs: BTreeMap<_, _> = fixture.docs.iter().map(|doc| (&doc.id, doc)).collect();
        assert_eq!(docs.len(), 20);
        assert_eq!(fixture.cases.len(), 84);
        assert!(fixture
            .docs
            .iter()
            .all(|doc| !frozen_sources.contains(&doc.source)));
        let mut pairs = BTreeMap::<_, Vec<_>>::new();
        for case in &fixture.cases {
            assert!(!frozen_ids.contains(&case.id));
            assert!(!frozen_queries.contains(&case.query));
            assert_eq!(case.split, "test");
            assert_eq!(case.kb, INDEX);
            let gold = docs[&case.gold[0]];
            assert_eq!(gold.source, case.source);
            assert_eq!(gold.kb, INDEX);
            let manual = MANUALS.iter().find(|m| m.kb == case.source).unwrap();
            let lang = LANGUAGES.iter().position(|l| *l == case.language).unwrap();
            assert!(case
                .history
                .first()
                .unwrap()
                .text
                .contains(manual.task[lang]));
            assert!(case
                .history
                .last()
                .unwrap()
                .text
                .contains(manual.task[lang]));
            if let Some(pair) = &case.pair {
                pairs.entry(pair).or_default().push(case);
            }
        }
        assert_eq!(pairs.len(), 36);
        for pair in pairs.values() {
            assert_eq!(pair.len(), 2);
            assert_eq!(pair[0].query, pair[1].query);
            assert_ne!(pair[0].history, pair[1].history);
            assert_ne!(pair[0].gold, pair[1].gold);
        }
    }

    #[test]
    fn checked_adversarial_fixture_matches_generator() {
        let checked: Fixture = serde_json::from_str(include_str!("../../data/adversarial.json"))
            .expect("valid checked adversarial fixture");
        assert_eq!(generate(), checked);
    }
}
