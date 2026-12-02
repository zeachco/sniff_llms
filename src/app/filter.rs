//! The tab filter: the text the user typed after `/`, and which chats it keeps
//! in the tab bar.

use crate::app::App;
use crate::chat::Chat;

impl Chat {
    /// True when each word of `filter` is in the id, the name, the model, the
    /// client or the backend of this chat. A word with the prefix `!` must be
    /// in none of them. Case is ignored. An empty filter matches every chat.
    pub(crate) fn matches(&self, filter: &str) -> bool {
        let fields = [
            Some(self.id()),
            self.name.as_deref(),
            Some(self.model.as_str()),
            self.client.as_deref(),
            self.backend.as_deref(),
        ];
        // A newline between the fields keeps a word from matching across two.
        let searched = fields
            .into_iter()
            .flatten()
            .collect::<Vec<_>>()
            .join("\n")
            .to_lowercase();
        filter
            .to_lowercase()
            .split_whitespace()
            .all(|word| match word.strip_prefix('!') {
                // A `!` with no text yet excludes nothing, so the tab bar does
                // not go empty while the user types.
                Some("") => true,
                Some(excluded) => !searched.contains(excluded),
                None => searched.contains(word),
            })
    }
}

impl App {
    /// Index of each chat the filter keeps, in tab order.
    pub(crate) fn visible(&self) -> Vec<usize> {
        (0..self.chats.len())
            .filter(|&index| self.chats[index].matches(&self.filter))
            .collect()
    }
    /// Index of the chat the panes show: the selected chat, if the filter
    /// keeps it. `None` when there is no chat or the filter keeps none.
    pub(crate) fn shown(&self) -> Option<usize> {
        let chat = self.chats.get(self.selected)?;
        chat.matches(&self.filter).then_some(self.selected)
    }
    /// If the filter hides the selected chat, select the first chat it keeps.
    /// If the filter keeps no chat, the selection stays and `shown` is `None`.
    pub(crate) fn select_visible(&mut self) {
        let visible = self.visible();
        if !visible.contains(&self.selected)
            && let Some(&first) = visible.first()
        {
            self.selected = first;
        }
    }
    /// Select the next or the previous chat the filter keeps, wrapping around.
    pub(crate) fn step(&mut self, forward: bool) {
        let visible = self.visible();
        let Some(last) = visible.len().checked_sub(1) else {
            return;
        };
        let next = match visible.iter().position(|&index| index == self.selected) {
            None => 0,
            Some(at) if forward => (at + 1) % visible.len(),
            Some(at) => at.checked_sub(1).unwrap_or(last),
        };
        self.selected = visible[next];
    }
    /// Close the filter prompt and remove the filter.
    pub(crate) fn clear_filter(&mut self) {
        self.filter_edit = false;
        self.filter.clear();
        self.status = "filter cleared".into();
    }
}
