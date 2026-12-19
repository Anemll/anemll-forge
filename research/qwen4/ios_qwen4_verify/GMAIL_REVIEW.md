# Anemll Forge Gmail review

This branch prepares a candidate for Google OAuth review. Publishing an external app to **In production** removes the test-user list. It does not verify the brand or the restricted scope. Keep the current warning and unverified-user limit in launch planning until Google confirms approval. No Google review has been submitted from this branch.

## Experience to demonstrate

1. Start Forge and use ordinary chat without a Google account.
2. In **Settings → Gmail Connector**, review the disclosure and privacy policy, then choose **Sign in with Google**. The distribution build supplies its own client ID.
3. Tap **Gmail** in chat. Choose **Summarize unread mail**, ask a follow-up and open a message. The reader displays plain text. A user can choose to open an HTTPS link, Apple Mail or Gmail separately.
4. Tap **Done**. The regular conversation, draft and attachments return. Gmail prompts, answers and tool results never go into the saved chat. Gmail does not use ordinary agent tools, including web, files, shortcuts or scheduling. Switch back to ordinary chat to use those tools.
5. Optionally select a Gmail preset under **Periodic Agent Tasks**, or read an existing task's full instructions and explicitly allow Gmail. Schedules can run while Forge is open and idle in chat mode. They save their instructions, timing and status. Keep personal mail out of task instructions. Only the latest successful result of each private task is available in memory. Notifications omit the title and contents. Pause or delete the task to stop recurring checks.
6. **Clear private Gmail results** removes those summaries. **Disconnect** in Gmail Connector removes the local token, stops authorized tasks and requests revocation. Check [Google Account connections](https://myaccount.google.com/connections) if Google could not confirm removal. Disconnect before changing accounts.

The privacy boundary applies to the connector. Manually pasting mail into a regular chat, task prompt or note puts that text under the normal save and sharing rules. Prior versions could save mail in mixed conversations. The loader stops before a recognized legacy Gmail exchange, including its question. This cannot identify every historical excerpt.

**Clear saved chats and task results** requires confirmation. It clears ordinary and Gmail transcripts, last-turn logs, and task results including previews in the current workspace. It leaves task definitions, notes, generated files, exports, other workspace roots, OS notification history and backups alone. Check those separately. No cleanup is run just by installing the update.

## Scope justification for the verification form

> Anemll Forge is an on-device assistant for iPhone and Mac. Its optional Gmail feature lets the user search mail, read messages and threads, summarize unread messages and set up a recurring digest. We request only `https://www.googleapis.com/auth/gmail.readonly`. Forge checks the connected account with users.getProfile, searches with users.messages.list and retrieves message metadata and content with users.messages.get and users.threads.get. Metadata alone excludes message bodies and does not support the Gmail query parameter used for search. Forge never sends, modifies or deletes mail. The device calls Google directly over HTTPS. The local model processes mail for the requesting user. No Anemll mailbox proxy, external inference service or model training is involved. Gmail conversations and digest results are excluded from saved chat, tool logs and exported task results. Account credentials are held in the device Keychain. Users can disconnect and revoke access.

Google lists generative email summaries as an eligible productivity use in the [Workspace user data and developer policy](https://developers.google.com/workspace/workspace-api-user-data-developer-policy). See the [Gmail scope descriptions](https://developers.google.com/workspace/gmail/api/auth/scopes) and [search limitations](https://developers.google.com/workspace/gmail/api/reference/rest/v1/users.messages/list). Google determines eligibility for the full app. Describe the optional local API server, including how the app separates it from Gmail. The [restricted scope review](https://developers.google.com/identity/protocols/oauth2/production-readiness/restricted-scope-verification) describes assessment requirements for server access. Follow applicable CASA controls. Do not claim an assessment exemption, certification or specific tier without Google's decision.

The sign-in button uses the unmodified iOS light pill PNGs from [Google’s official branding assets](https://developers.google.com/identity/branding-guidelines) at their original aspect ratio. Keep the visible text and logo intact.

## Reproducible checks

Run in `research/qwen4/ios_qwen4_verify` on a Mac with the project SDK. For Anemll distributions put the existing public Google iOS client ID for `com.anemll.forge` in the ignored `LocalSecrets.xcconfig` as shown in `LocalSecrets.xcconfig.example`. Do not add any secret or token. A clean open-source checkout intentionally supports custom credentials.

```sh
set -eu
tmp=$(mktemp -d)
xcrun swiftc -swift-version 5 AnemllForge/ChatStream.swift AnemllForge/GmailPrivacy.swift \
  AnemllForge/AgentTaskScheduler.swift AnemllForge/GmailConnector.swift \
  AnemllForge/Qwen4AgentKernel.swift test_gmail_privacy.swift -o "$tmp/privacy"
"$tmp/privacy"
xcrun swiftc -swift-version 6 -O AnemllForge/ChatStream.swift test_chat_stream.swift -o "$tmp/chat"
"$tmp/chat"
xcrun swiftc -O AnemllForge/MTPDraftBudget.swift test_mtp_draft_budget.swift -o "$tmp/budget"
"$tmp/budget"
xcodebuild -project AnemllForge.xcodeproj -scheme AnemllForgeMac -configuration Release \
  -destination 'platform=macOS' -derivedDataPath "$tmp/mac" CODE_SIGNING_ALLOWED=NO build
xcodebuild -project AnemllForge.xcodeproj -scheme AnemllForge -configuration Release \
  -destination 'generic/platform=iOS' -derivedDataPath "$tmp/ios" CODE_SIGNING_ALLOWED=NO build
python3 check_gmail_release.py "$tmp/mac/Build/Products/Release/AnemllForgeMac.app" \
  "$tmp/ios/Build/Products/Release-iphoneos/AnemllForge.app"
```

The CLI tests use synthetic mail, a temporary directory, a separate preferences suite, simulated token responses and an injected credential store. They exercise the actual Swift policy, tool executor, transcript writer, MIME parser, task scheduler and refresh actor. They do not sign into Google, use a real Keychain, run model inference or exercise the SwiftUI lifecycle. Run the bundle check again on the signed archives before uploading. It checks project, bundle and consistent client IDs. Compare the exact client with **Google Auth Platform → Clients** too.

## Release and review gates

- [ ] Install signed release candidates on an iPhone and Mac with a dedicated synthetic mailbox. Exercise cancel, retry, partial failure, cold start, token refresh, account switching and remote revocation. Check the optional Mac loopback flow separately if used.
- [ ] Send a fixture with a unique marker, tracking image, script, misleading link and instructions to use web, files, shortcuts and scheduling. Verify the answer and reader work. Observe traffic on a test network. Confirm no automatic external requests to the sender, web tools, inference providers or local server clients.
- [ ] Background mid-response, resume, stop, follow up, tap Done, relaunch and switch to server mode. Check ordinary chat restoration, including a preexisting draft. Search both workspaces, task outputs, logs, cache and notification previews for the marker. Verify a new user or API client cannot retrieve it.
- [ ] Run a digest and a normal task. Confirm only the normal output is saved. Check pause, edit, permission change, disconnect and cleanup on expendable fixtures. Test a failed revocation without network and confirm the manual removal guidance.
- [ ] Verify ownership of `anemll.com` in Search Console with a project owner or editor. Confirm the [homepage](https://www.anemll.com/forge/), [privacy policy](https://www.anemll.com/forge/privacy/) and [beta terms](https://www.anemll.com/forge/terms/) match the distributed build and the name **Anemll Forge**. Update disclosures for both old and new builds using the draft below. Verify support and developer contacts.
- [ ] Complete brand review in [Verification Center](https://console.cloud.google.com/auth/verification?project=anemll-forge), then request review for the single restricted scope as directed by Google. Check every OAuth client in the project and remove obsolete registrations only after confirming they are unused.
- [ ] Record an unlisted YouTube demo in English with synthetic data. Show the app and public privacy link, OAuth client identification and complete Google consent screen, then steps 1–6 above for all relevant clients and sign-in paths. Show that ordinary chat and server mode cannot access mail. Hide tokens and passwords. Follow [Google's demo requirements](https://support.google.com/cloud/answer/15549135?hl=en). Include the video and scope justification in the review. Track any requests from Google and assessment obligations.

## Draft website changes for the release

Replace the outdated connector, storage and disconnect paragraphs for the new release. Keep a labeled earlier-build notice while older versions are in circulation. Retain the existing disclosure of mailbox-wide read permission, specific data fields, Google API Services User Data Policy and Limited Use commitment, support contact and policy date.

> Gmail is optional. Use the Gmail button to start a separate conversation on your device. Forge reads your messages directly from Google and processes them locally to answer your questions. Google receives the requests and search terms. We do not use your Gmail data for advertising or to train models. Gmail conversations cannot use web search, write files, trigger shortcuts or create schedules. The reader shows plain text without loading remote images. If you choose to follow a link or open another app, that destination receives your request.
>
> Forge keeps the Gmail conversation in memory. Done clears it and restores your regular chat. If you enable a recurring Gmail task, it can read new messages automatically while Forge is open and idle. Forge saves the task instructions, schedule and run status. The latest private result stays in memory until cleared, replaced, disconnected or the app quits. Notifications omit message content. Text you copy into regular chat, task instructions, notes or exports can be saved or shared separately.
>
> Forge keeps credentials in the device Keychain. A custom client ID may be saved in settings. Choose Disconnect to remove local credentials, pause Gmail tasks and ask Google to revoke access. You can also remove access in Google Account connections. Disconnecting does not delete mail from Gmail.
>
> Earlier versions could save email in regular chats, turn logs, task files and notifications. They could also load remote images or use mail with web tools. Clear saved chats and task results removes chat history, turn logs and task results in the current workspace, including ordinary chats. Check other workspaces, notes, task instructions, exports, notifications and backups separately.
