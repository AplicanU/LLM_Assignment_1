# Spot-check: 15 random pairs (seed 42)

Each pair was checked against its cited source page for: grounded in source, own words, answers the question, 1-3 sentences. Verdicts are stored in data/spot_check_verdicts.json. FIXED pairs are shown in their corrected form.

**Result: 12 OK as written, 3 fixed, 0 removed.**

## 1. [factual] nist_sp800-61r2_incident_handling p48
**Q:** When should a lessons learned meeting take place after an incident, and who should attend?

**A:** It should be held within several days after a major incident ends and involve all of the parties who took part; smaller incidents can be reviewed periodically, several in one session, when resources allow. The meeting provides closure by reviewing what happened, how the team intervened and how well that intervention worked.

*52 words · 2 sentences · longest shared run 6 words · grounding 0.71*

**Verdict:** OK: timing (within several days), attendees (all involved parties) and optional periodic review of lesser incidents all match p48.

## 2. [factual] nist_sp800-40r4_patch_management p10
**Q:** Which risk responses remove a vulnerability completely without sacrificing functionality?

**A:** Only applying a patch or update, or upgrading to a version that no longer contains the flaw, eliminates the vulnerability while keeping all features. Other options either leave the flaw in place behind compensating controls or remove the functionality, for example by uninstalling the software.

*45 words · 2 sentences · longest shared run 6 words · grounding 0.38*

**Verdict:** OK: restates p10's 'only forms of risk response that can completely eliminate the vulnerabilities without removing functionality'. Low lexical grounding (0.38) is paraphrase.

## 3. [factual] rhel9_configuring_basic_system_settings p58
**Q:** Explain the structure of a sudoers authorization rule.

**A:** A rule follows the pattern username hostname=(run_as_user:run_as_group) /absolute/path/to/command, and a leading % in the first field refers to a group instead of a user. Omitting the run-as section lets the command run as root, and adding options after the command path restricts the user to exactly those arguments.

*48 words · 2 sentences · longest shared run 4 words · grounding 0.47*

**Verdict:** OK: format, % for groups, omitted run-as means root, and argument restriction all match p58.

## 4. [factual] rhel9_configuring_basic_system_settings p15
**Q:** What subnet mask does NetworkManager apply if I enter a static address without one?

**A:** When no prefix is supplied, NetworkManager assumes a /32 mask for an IPv4 address and a /64 prefix for an IPv6 address. To avoid an unintended prefix, enter every static address together with its mask in CIDR notation when you configure the connection.

*43 words · 2 sentences · longest shared run 2 words · grounding 0.58*

**Verdict:** OK: /32 for IPv4 and /64 for IPv6 match p15. The advice to use CIDR mirrors the page's instruction.

## 5. [factual] rhel9_configuring_and_managing_networking p341
**Q:** In a tc htb class, what do the rate and ceil parameters and the classid mean?

**A:** The rate value is the normal bandwidth limit for the class, 1 Mbit/s in Red Hat's example, while ceil is the upper limit it may burst to, 2 Mbit/s. A classid such as 1:100 combines the parent qdisc's number with the class number beneath it.

*45 words · 2 sentences · longest shared run 2 words · grounding 0.62*

**Verdict:** OK: 1 Mbit/s rate, 2 Mbit/s ceil and the 1:100 classid breakdown match p341. 'Burst to' is a fair paraphrase of 'upper limit'.

## 6. [factual] nist_sp800-61r2_incident_handling p75
**Q:** What qualifies as a computer security incident? Give some examples.

**A:** An incident is a violation of computer security policy, acceptable use policy or standard security practice. Typical examples are a botnet flooding a web server until it crashes, malware disguised as an emailed report, a criminal threatening to publish stolen data unless paid, and a user sharing pirated software over peer-to-peer networks.

*52 words · 2 sentences · longest shared run 8 words · grounding 0.49*

**Verdict:** OK: definition and all four examples match the FAQ on p75, in own words.

## 7. [procedural] nist_sp800-61r2_incident_handling p41
**Q:** How should incident handlers document an incident while it is still in progress?

**A:** Recording should begin as soon as an incident is suspected, with every fact and action timestamped and every document dated and signed by the handler. Working in pairs, where one person logs events while the other performs technical tasks, makes the record more systematic and keeps it usable as legal evidence.

*51 words · 2 sentences · longest shared run 5 words · grounding 0.55*

**Verdict:** OK: timestamps, dated and signed documents, two-person teams and use as legal evidence all match p40-41.

## 8. [factual] ubuntu_server_guide p467
**Q:** What does the Unattended-Upgrade::Postpone-Wait-Time option control?

**A:** It defines how many seconds a user has to send a postpone request after being prompted about pending updates. If no request arrives within that window, the updates begin installing as normal.

*32 words · 2 sentences · longest shared run 7 words · grounding 0.71*

**Verdict:** OK: matches the 'Prompt duration' paragraph on p467.

## 9. [factual] nist_sp800-61r2_incident_handling p29
**Q:** Which skills should we look for when staffing a computer security incident response team?

**A:** NIST names system administration, network administration, programming, technical support and intrusion detection as the critical technical skills. Critical thinking, teamwork and communication skills are also needed, because the team's credibility and proficiency depend largely on these abilities of its members.

*40 words · 2 sentences · longest shared run 9 words · grounding 0.75*

**Verdict:** FIXED: the first version added 'problem solving' and said soft skills 'matter just as much', neither of which is on p29. Rewritten to the page's wording (critical thinking, teamwork and communication 'also needed').

## 10. [comparative] ubuntu_server_guide p981
**Q:** What is the difference between -Djava.security.properties= and -Djava.security.properties== when starting a Java app?

**A:** With a single equals sign, the settings in the named file are appended to those in the main java.security file. With two equals signs the alternate file completely overrides the main file, and administrators can forbid both by setting security.overridePropertiesFile to false.

*42 words · 2 sentences · longest shared run 3 words · grounding 0.62*

**Verdict:** OK: append vs override and security.overridePropertiesFile=false match p981.

## 11. [comparative] rhel9_security_hardening p60
**Q:** How does SCAP Workbench compare with the oscap command-line tool?

**A:** SCAP Workbench is a graphical tool from the scap-workbench package that scans a local or remote system, can remediate it, and produces reports from data stream content. It offers only a subset of what the oscap command-line utility can do, so oscap remains the more capable option.

*47 words · 2 sentences · longest shared run 3 words · grounding 0.68*

**Verdict:** OK: GUI, local or remote scan, remediation, reports, and limited functionality vs oscap all match p60.

## 12. [comparative] nist_sp800-40r4_patch_management p15
**Q:** What separates proactive patching from reactive patching?

**A:** Reactive patching rushes out a fix only after a severe vulnerability is being widely exploited, whereas proactive patching corrects many vulnerabilities before exploitation becomes likely. Proactive work costs more effort up front but lets any disruption from a failed patch be handled on the organization's own schedule instead of during incident response.

*52 words · 2 sentences · longest shared run 7 words · grounding 0.54*

**Verdict:** OK: definitions and the 'on the organization's schedule' consequence match p15.

## 13. [comparative] nist_sp800-40r4_patch_management p15
**Q:** Compare deploying patches quickly with testing them thoroughly before rollout.

**A:** Rapid deployment shrinks the window attackers have to exploit a flaw but raises the chance of disrupting operations because little testing was done. Thorough testing lowers that operational risk but leaves systems exposed longer, consumes staff time, and may still miss problems.

*42 words · 2 sentences · longest shared run 2 words · grounding 0.44*

**Verdict:** OK: the speed vs testing trade-off, staff resources and 'might still miss problems' all match p15.

## 14. [factual] nist_sp800-61r2_incident_handling p40
**Q:** Why does NIST recommend keeping all host clocks synchronized for incident analysis?

**A:** If devices report events with inconsistent clock settings, correlating those events across different logs becomes much harder. Keeping hosts in sync with a protocol such as NTP also strengthens the logs as evidence, because every log then shows the same timestamp for an attack instead of several conflicting times.

*49 words · 2 sentences · longest shared run 2 words · grounding 0.38*

**Verdict:** FIXED: the first version said every source 'records the attack at the same moment', which misstates p40's point. The point is that logs show consistent timestamps. Rewritten.

## 15. [procedural] rhel9_configuring_and_managing_networking p312
**Q:** How can two interfaces on one host use the same IP address with VRF?

**A:** Create a VRF device bound to its own routing table, for example ip link add dev blue type vrf table 1001, bring it up, attach enp1s0 with ip link set dev enp1s0 master blue, and assign the address. Then repeat with a second VRF such as red on table 1002, attach enp7s0 to it, and give enp7s0 the same address and subnet mask that enp1s0 uses in the blue domain.

*70 words · 2 sentences · longest shared run 9 words · grounding 0.76*

**Verdict:** FIXED: the first version justified reuse by 'separate routing domain', a reason that is not on the cited page (p312). Rewritten to only the page's steps: a second VRF on table 1002, enp7s0 attached, same address and mask.
