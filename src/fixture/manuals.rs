use super::Manual;

// Original support notes. All products, interfaces and procedures below are fictional.
macro_rules! manual {
    (
        $split:literal, $kb:literal, $product:literal, [$a:literal, $b:literal];
        $title:literal, [$en:literal, $hi:literal, $rom:literal];
        [$as:literal, $bs:literal];
        $near_title:literal, [$an:literal, $bn:literal];
        $standalone_title:literal, [$sen:literal, $shi:literal, $srom:literal], $standalone_steps:literal
    ) => {
        Manual {
            split: $split,
            kb: $kb,
            product: $product,
            editions: [$a, $b],
            title: $title,
            task: [$en, $hi, $rom],
            steps: [$as, $bs],
            near_title: $near_title,
            near_steps: [$an, $bn],
            standalone_title: $standalone_title,
            standalone: [$sen, $shi, $srom],
            standalone_steps: $standalone_steps,
        }
    };
}

pub(super) const MANUALS: &[Manual] = &[
    manual!(
        "train", "vellum", "Vellum", ["Vellum Dock 40", "Vellum Dock 70"];
        "Set a default scan destination",
        ["I want new scans to go to the reception folder automatically.", "नई स्कैन फ़ाइलें अपने आप स्वागत-कक्ष वाले फ़ोल्डर में भेजनी हैं।", "Naye scans ko automatically reception wale folder mein bhejna hai."];
        ["Open Operations → Scan Routing, choose Shared Folder, and mark Reception as the primary destination.", "In Profiles → Intake Rules, edit the Default profile and select Reception under Save To."];
        "Set a destination for exported scan history",
        ["Under Reports → Scan History choose the folder that receives the weekly history export.", "Under Audit → Export Jobs edit the scan-history job and pick an export destination."];
        "Change the audible scan completion tone",
        ["How do I turn down the sound after a Vellum scan finishes?", "Vellum पर स्कैन पूरा होने की आवाज़ कैसे कम करूँ?", "Vellum scan khatam hone ki beep ka volume kaise ghataun?"],
        "Use Device Preferences → Sounds → Completion. The volume change applies to all scanning profiles."
    ),
    manual!(
        "train", "flint", "FlintLedger", ["FlintLedger Branch", "FlintLedger Studio"];
        "Reopen a submitted expense report",
        ["I need to edit an expense report I already sent for approval.", "मंज़ूरी के लिए भेजी हुई खर्च रिपोर्ट में बदलाव करना है।", "Approval ke liye bheji hui expense report ko edit karna hai."];
        ["In Branch, open Expenses → Pending Approval and select Return to Draft before the approver acts.", "In Studio, open Review Inbox, filter for My Submissions, and use Withdraw beside the request."];
        "Reopen a settled supplier credit",
        ["Find the settled supplier credit under Payables → Adjustments, then select Reopen Credit.", "In Suppliers → Credits, use Manage Status to mark the settled credit as Open."];
        "Export the employee reimbursement schedule",
        ["Where can I download the FlintLedger employee reimbursement calendar?", "FlintLedger में कर्मचारियों की प्रतिपूर्ति का कैलेंडर कहाँ से डाउनलोड करूँ?", "FlintLedger ka employee reimbursement calendar kahan se download karun?"],
        "Go to Finance Calendar and download the employee schedule as CSV. Supplier payment dates are not included."
    ),
    manual!(
        "train", "alderswitch", "AlderSwitch", ["AlderSwitch RS8", "AlderSwitch RS12"];
        "Assign the guest VLAN to a physical port",
        ["I need to make wall jack 6 an untagged guest-network port.", "दीवार का जैक 6 बिना टैग वाला अतिथि नेटवर्क पोर्ट बनाना है।", "Wall jack 6 ko untagged guest network port banana hai."];
        ["Open Switch Ports → Port 6, set Mode to Access, then choose Guest VLAN as the untagged VLAN.", "Go to Networks → Guest → Membership, set Port 6 to Untagged, and apply the change."];
        "Assign the guest VLAN to a wireless tunnel",
        ["In Wireless Uplinks → Tunnels, apply Guest VLAN to the tunnel profile rather than to a physical port.", "Open Wireless Controller → Tunnel Groups, then set Guest VLAN as the tunnel egress VLAN."];
        "Locate the current port error counters",
        ["Where do I see frame errors for one AlderSwitch port?", "AlderSwitch के किसी एक पोर्ट की फ़्रेम त्रुटियाँ कहाँ दिखती हैं?", "AlderSwitch ke ek port ke frame errors kidhar dekhun?"],
        "Open Diagnostics → Interface Statistics, select the port, and read FCS and alignment counters."
    ),
    manual!(
        "train", "morrow", "MorrowCam", ["MorrowCam Field 2", "MorrowCam Field 4"];
        "Limit recording to motion in a marked zone",
        ["I want recording only for movement inside the loading bay outline.", "रिकॉर्डिंग सिर्फ़ लोडिंग बे की खींची हुई सीमा के भीतर हलचल पर होनी चाहिए।", "Recording sirf loading bay ki marked boundary ke andar motion par chahiye."];
        ["Go to Motion → Mask, draw the loading bay area, and set the recording trigger to Zone Motion.", "In Rules → Event Sources pick Zone Activity, select the loading bay polygon, and attach Record Clip."];
        "Mute notifications for a marked zone without changing recordings",
        ["Use Motion → Mask → Alert By Zone and switch off messages. The recording trigger remains unchanged.", "In Rules → Notifications pause the zone's Push destination. Leave its Record Clip action enabled."];
        "Verify the local recording drive health",
        ["How do I check the MorrowCam recording drive for errors?", "MorrowCam की रिकॉर्डिंग डिस्क में त्रुटियाँ कैसे जाँचूँ?", "MorrowCam ki recording drive mein errors kaise check karun?"],
        "Open Storage Status → Drive Health and run the short media check. This does not remove clips."
    ),
    manual!(
        "train", "fenwick", "Fenwick", ["Fenwick Desk 1", "Fenwick Desk 3"];
        "Return a checked-out book after its barcode is damaged",
        ["The barcode on a borrowed book is unreadable. I still need to check it back in.", "उधार ली किताब का बारकोड पढ़ा नहीं जा रहा है। उसकी वापसी दर्ज करनी है।", "Borrowed kitaab ka barcode read nahin ho raha. Phir bhi return log karna hai."];
        ["Under Loans → Patron Lookup open the active loan and choose Check In Without Scan.", "Use Desk Actions → Exception Return, enter the accession number, and select Confirm Return."];
        "Replace an unreadable library card barcode",
        ["In Patrons → Cards open the account and assign a replacement card barcode.", "Use Desk Actions → Replace Patron Card. This does not return any open loans."];
        "Print a summary of items due next week",
        ["Can I print a list of Fenwick items due back next week?", "Fenwick में अगले हफ़्ते लौटाई जाने वाली किताबों की सूची प्रिंट हो सकती है?", "Fenwick mein agle hafte due items ki list print kar sakte hain?"],
        "Use Circulation Reports → Upcoming Due Dates. Select next week's date range and print the result."
    ),
    manual!(
        "train", "cinder", "CinderGauge", ["CinderGauge Cabinet", "CinderGauge Rail"];
        "Change the pressure alarm threshold",
        ["I need the high-pressure alarm to go off at a different reading.", "ऊँचे दबाव का अलार्म अलग मान पर बजना चाहिए।", "High-pressure alarm ka trigger reading badalna hai."];
        ["Open Alarms → Thresholds, edit High Pressure, and save the new limit in the displayed unit.", "On the controller use Set Points → Safety → Pressure Upper. Press Apply twice to confirm."];
        "Change the pressure polling interval",
        ["In Channels → Pressure set the polling interval. Alarm thresholds are unaffected.", "Use Inputs → Pressure Sensor → Sample Rate to adjust readings per second independently of alarms."];
        "Find the current pressure-unit conversion",
        ["Where does CinderGauge show the mapping from kPa to psi?", "CinderGauge में kPa से psi का रूपांतरण कहाँ दिखता है?", "CinderGauge mein kPa ka psi conversion kidhar dikhta hai?"],
        "See Utilities → Unit Reference. The selected display unit does not alter the stored engineering values."
    ),
    manual!(
        "train", "linden", "LindenQueue", ["LindenQueue Relay", "LindenQueue Orbit"];
        "Release a held parcel label without generating another charge",
        ["A parcel label is stuck in suspended status, and I don't want to pay twice.", "पार्सल लेबल रुका हुआ है और दोबारा शुल्क नहीं देना है।", "Parcel label suspended hai aur double charge nahin chahiye."];
        ["Go to Shipping → Held Labels, select the original label, and choose Release Existing.", "Open Dispatch Console → Exceptions and select Resume Original Label. Do not choose Issue New."];
        "Void a held parcel label and request a refund",
        ["In Shipping → Held Labels choose Void and open a refund request rather than reusing the label.", "Open Dispatch Console → Exceptions and use Void Postage. The suspended label cannot be resumed after this."];
        "Download a courier pickup manifest",
        ["How can I get today's LindenQueue courier collection sheet?", "LindenQueue से आज की कूरियर पिकअप सूची कैसे निकालूँ?", "Aaj ki LindenQueue courier pickup manifest kaise nikaalun?"],
        "In Handover → Manifests, choose today's pickup slot and select Download Collection Sheet."
    ),
    manual!(
        "train", "harborlight", "HarborLight", ["HarborLight Beam", "HarborLight Beacon"];
        "Change the weekly rotation for the on-call phone",
        ["I need the next on-call week to ring a different person.", "अगले ड्यूटी सप्ताह में कॉल किसी दूसरे व्यक्ति को जाना चाहिए।", "Agli on-call week mein call kisi aur person ko jaana chahiye."];
        ["Open Rotations → Weekly Route and edit the assignee for the open week.", "Go to Schedule Board, choose the phone escalation lane, and drag the incoming owner onto the week."];
        "Change the weekly digest distribution list",
        ["Under Reporting → Weekly Digest add or remove email recipients. On-call routes are not changed.", "Use Broadcasts → Timed Digests to change the weekly email audience, not the phone escalation lane."];
        "Audit who answered the last escalation",
        ["Where can I audit who took the last HarborLight escalation call?", "HarborLight की पिछली एस्केलेशन कॉल किसने उठाई, यह कहाँ देखूँ?", "HarborLight ki last escalation call kisne uthai, kidhar dekhun?"],
        "Open Escalation Journal, sort newest first, and read Acknowledged By on the latest call."
    ),
    manual!(
        "dev", "midway", "MidwayLab", ["MidwayLab Slate", "MidwayLab Tile"];
        "Resend a failed specimen pickup request",
        ["The specimen pickup request failed to send; I need to retry the same request.", "नमूना लेने का अनुरोध भेजा नहीं गया। उसी अनुरोध को फिर भेजना है।", "Sample pickup request send nahin hua. Wahi request retry karna hai."];
        ["In Logistics → Outgoing Requests locate the failed pickup request and press Retry Delivery.", "Open Collection Board → Pickup Exceptions, select the failed request, and choose Resend to Carrier."];
        "Resend a failed sample result notification",
        ["In Results → Outbound Mail choose Retry Notification. This sends the existing report, not a pickup request.", "Open Results Board → Delivery Exceptions and use Resend Result beside the report."];
        "Print an unused specimen tray label",
        ["How do I get a blank MidwayLab specimen tray label?", "MidwayLab में नमूने की ट्रे का खाली लेबल कैसे निकालूँ?", "MidwayLab ka blank specimen tray label kaise nikaalun?"],
        "Use Supplies → Tray Labels and choose Blank Template. Don't assign it to an existing request."
    ),
    manual!(
        "dev", "minnow", "MinnowBoard", ["MinnowBoard Room", "MinnowBoard Hall"];
        "Clear a saved input source from the startup display",
        ["I do not want the same video input coming up whenever the display starts.", "स्क्रीन चालू होते ही वही वीडियो इनपुट अपने आप नहीं आना चाहिए।", "Display start hote hi wahi video input auto nahin aana chahiye."];
        ["In Display → Boot Input change Startup Source to Last Used. Then restart the display.", "Open Admin Panel → Power-On Layout, clear Forced Source, and apply the modified layout."];
        "Clear a saved audio output source",
        ["In Sound → Routing choose Reset Saved Output. This does not change the startup video source.", "Open Admin Panel → Audio Presets and remove the saved output preset."];
        "Change the dimming start time",
        ["Where can I set when the MinnowBoard screen starts dimming?", "MinnowBoard की स्क्रीन कब मंद होनी शुरू हो, यह कहाँ तय करूँ?", "MinnowBoard screen ka dimming start time kahan set karun?"],
        "Set the active-hours end time under Energy → Dimming Schedule. Changing startup source is not necessary."
    ),
    manual!(
        "dev", "sable", "SableArchive", ["SableArchive Vault", "SableArchive Shelf"];
        "Exclude a legal-hold collection from bulk deletion",
        ["I have a collection under hold. It must not be removed by the cleanup job.", "एक संग्रह कानूनी रोक में है। सफ़ाई के दौरान उसे मिटाया नहीं जाना चाहिए।", "Ek collection legal hold pe hai. Cleanup job mein delete nahin hona chahiye."];
        ["In Retention → Exclusions select the collection, choose Hold, and save before the deletion run.", "Use Cleanup Plans → Targets and check Skip Collections on Hold for the current plan."];
        "Exclude a legal-hold collection from duplicate detection",
        ["In Discovery → Deduplication add the collection to Skip List. Retention jobs are configured separately.", "Use Cleanup Plans → Duplicate Scan → Ignore Collections. This does not guard against deletion."];
        "Find the archive transfer checksum",
        ["Where is the checksum for a SableArchive transfer I just completed?", "अभी पूरा हुए SableArchive स्थानांतरण का चेकसम कहाँ मिलेगा?", "Abhi complete hue SableArchive transfer ka checksum kidhar milega?"],
        "Go to Transfer History, open the finished job, and download Verification Summary."
    ),
    manual!(
        "dev", "wren", "WrenHeat", ["WrenHeat Mini", "WrenHeat Plus"];
        "Resume scheduled heating after a temporary manual override",
        ["The thermostat is holding a temperature manually. I want the timetable back.", "थर्मोस्टैट में हाथ से तय तापमान लगा है। फिर से समय-सारणी चलानी है।", "Thermostat manual temperature pe hold hai. Schedule wapas chalu karna hai."];
        ["On the home screen select Override, then tap Resume Plan.", "Open Control → Active Override and choose End Hold. The next heating schedule takes over."];
        "Resume a scheduled fan cycle after a temporary manual override",
        ["Use Airflow → Fan Mode → Follow Fan Plan. The heating hold remains active.", "Under Control → Ventilation choose End Fan Hold to restore normal airflow timing."];
        "Read the outdoor temperature sensor",
        ["Where does WrenHeat show the outdoor sensor temperature?", "WrenHeat बाहर के सेंसर का तापमान कहाँ दिखाता है?", "WrenHeat pe bahar ke sensor ka temperature kahan dikhta hai?"],
        "Open Status → Connected Sensors and select Outdoor Probe. The indoor temperature is shown separately."
    ),
    manual!(
        "test", "tideglass", "Tideglass", ["Tideglass Crane 6", "Tideglass Crane 9"];
        "Calibrate the unloaded hoist weight reading",
        ["The hook is empty, but the hoist shows a load. I need to zero the scale before weighing cargo.", "काँटा खाली है, फिर भी भार दिख रहा है। माल तौलने से पहले माप शून्य करना है।", "Hook khaali hai par load dikh raha hai. Cargo tolne se pehle scale zero karna hai."];
        ["From Service → Hoist Sensors pick Tare Empty Hook and confirm while the hook is stationary.", "Open Calibration Wizard → Load Cell, choose No Load, and wait for Stable before saving."];
        "Calibrate the unloaded boom length reading",
        ["Use Service → Boom Sensors → Set Retracted Length. The load-cell tare is unchanged.", "Open Calibration Wizard → Extension Position and save the reference with the boom retracted."];
        "Find the crane lift-cycle total",
        ["Where is the lifetime lift count on a Tideglass crane?", "Tideglass क्रेन पर अब तक की कुल उठानों की गिनती कहाँ मिलेगी?", "Tideglass crane ka lifetime lift count kidhar milega?"],
        "Read Completed Lifts in Maintenance → Service Counters. This is not the live load-cell reading."
    ),
    manual!(
        "test", "quartz", "QuartzRoom", ["QuartzRoom Node 11", "QuartzRoom Node 15"];
        "Stop automatic captions on new meetings",
        ["New meetings start showing captions without anyone turning them on. I want captions off by default.", "नई बैठकों में बिना चालू किए अपने आप लिखित संवाद दिखते हैं। शुरू में उन्हें बंद रखना है।", "Nayi meetings mein captions apne aap aa jaate hain. Default mein off chahiye."];
        ["Go to Meeting Defaults → Accessibility and clear Start Live Captions.", "Use Room Profiles → Default Profile → Live Captions and set Start Mode to Off."];
        "Stop automatic transcript export after meetings",
        ["In Meeting Defaults → Recordings turn off Export Transcript. Live captions are unchanged.", "In Room Profiles → After-Meeting Actions disable Export Transcript. The change only affects saved files."];
        "Locate the room microphone test",
        ["Where do I run a microphone test in QuartzRoom?", "QuartzRoom में माइक्रोफ़ोन की जाँच कहाँ से करूँ?", "QuartzRoom mein microphone test kahan run karun?"],
        "Open Room Health → Audio Test, speak after the tone, and check that the meter responds."
    ),
    manual!(
        "test", "opal", "OpalPress", ["OpalPress LabelJet R", "OpalPress LabelJet T"];
        "Align the cut line for a new label roll",
        ["The printer cuts across the label face after I change stock. I need to line up the cutter with the gap.", "रोल बदलने के बाद प्रिंटर लेबल के बीच में काट रहा है। कट लेबलों के बीच की जगह पर लगना चाहिए।", "Roll badalne ke baad print label ke beech cut ho raha hai. Cutter ko dono labels ke gap pe lana hai."];
        ["Under Media → Cutter Setup run Find Gap, then use a test strip to set Cut Offset.", "In Roll Wizard → Finishing, select Gap Cut and run Align Blade. Save the offset on the media profile."];
        "Align the print line for a new label roll",
        ["Under Media → Print Origin run Top Margin Calibration. The cutter offset is not changed.", "In Roll Wizard → Image Placement use Align Artwork with the left and top margin controls."];
        "Check remaining ribbon length",
        ["How do I see how much ribbon is left on the OpalPress printer?", "OpalPress प्रिंटर में बचा हुआ रिबन कितना है, यह कैसे देखूँ?", "OpalPress printer mein kitna ribbon bacha hai, kaise dekhun?"],
        "Open Supply Status and read Remaining under Transfer Ribbon. This page does not show media-roll length."
    ),
    manual!(
        "test", "shale", "ShaleHub", ["ShaleHub Bridge M", "ShaleHub Bridge X"];
        "Rotate the signing key for incoming webhooks",
        ["Incoming hook requests still use an old signing key. I need a new key for verifying the sender.", "आने वाले वेबहुक अनुरोध पुरानी हस्ताक्षर कुंजी इस्तेमाल करते हैं। प्रेषक की पुष्टि के लिए नई कुंजी चाहिए।", "Incoming webhook ke liye old signing key lagi hai. Sender verify karne ko nayi key chahiye."];
        ["In Connections → Inbound Hooks select the endpoint, create a pending verification key, and schedule the old key to expire.", "Use Integrations → Receivers → Verify Signatures and select Rotate Secret for the chosen receiver."];
        "Rotate the signing key for outgoing webhooks",
        ["In Connections → Outbound Hooks choose Rotate Signing Key. This changes signatures produced by ShaleHub.", "Use Integrations → Emitters → Sign Requests and replace the key used to sign outgoing requests."];
        "Find the last delivery attempt's HTTP status",
        ["Where can I see the last ShaleHub hook delivery status code?", "ShaleHub में वेबहुक भेजने की पिछली कोशिश का स्थिति कोड कहाँ दिखेगा?", "ShaleHub mein last webhook delivery ka status code kahan dikhega?"],
        "Open Delivery Journal, pick the hook, and inspect Response Status for the newest attempt."
    ),
    manual!(
        "test", "mica", "MicaDesk", ["MicaDesk Gate A", "MicaDesk Gate Z"];
        "Extend the expiry of an active visitor badge",
        ["The visitor is staying longer. I need today's badge to remain valid without printing a new one.", "अतिथि देर तक रुकेंगे। नया बैज छापे बिना आज वाले की वैधता बढ़ानी है।", "Visitor zyada der rukega. Naya badge print kiye bina aaj wale ki validity badhani hai."];
        ["Go to Visitor Log → Active Badges, open the badge, and edit Valid Until.", "Open Reception Console → Current Visits and select Extend Credential. Save the new checkout time."];
        "Extend the expiry of an active contractor badge",
        ["Go to Staff Access → Contractor Credentials and amend Expiry on the contractor record.", "Open Reception Console → Contractor Passes and use Renew Contractor Credential. Visitor badges are not listed."];
        "Export the evacuation muster list",
        ["How can I export a MicaDesk list of people currently inside for a muster?", "निकासी के समय MicaDesk से अभी अंदर मौजूद लोगों की सूची कैसे निकालूँ?", "Evacuation ke liye MicaDesk se abhi andar maujood logon ki list kaise export karun?"],
        "Open Safety → Live Occupancy and select Export Muster. The export covers all badges scanned in and not yet checked out."
    ),
    manual!(
        "test", "hollow", "HollowWell", ["HollowWell Hydro 3", "HollowWell Hydro 8"];
        "Change the refill alarm for the clean-water tank",
        ["I need the alert to come on sooner when the fresh-water tank is running low.", "साफ़ पानी की टंकी में पानी कम हो तो चेतावनी पहले आनी चाहिए।", "Fresh-water tank low ho toh warning thodi pehle chahiye."];
        ["In Levels → Fresh Reservoir change Refill Warning to a higher percentage.", "Open Notifications → Tank Rules, choose Potable, and edit Low-Level Trigger."];
        "Change the drain alarm for the waste-water tank",
        ["In Levels → Waste Reservoir adjust Drain Warning. Refill Warning is only for the fresh tank.", "Open Notifications → Tank Rules, choose Waste, and edit High-Level Trigger."];
        "Review yesterday's pump runtime",
        ["Where can I check how long the HollowWell pump ran yesterday?", "HollowWell का पंप कल कितनी देर चला, यह कहाँ देखूँ?", "Kal HollowWell pump kitni der chala, kahan check karun?"],
        "Open Pump Logs → Daily Totals, select yesterday, and read Active Runtime rather than Controller Uptime."
    ),
];
