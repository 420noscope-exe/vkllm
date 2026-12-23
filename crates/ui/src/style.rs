//! The window's look: its design system.
//!
//! Deep indigo surfaces, gray-violet support and one purple for what matters.
//! The colors are an iced [`Palette`]; the design system's lighter and darker
//! steps (`background-weak`, `primary-strong`, …) are the shades iced derives
//! from it, so widgets read them from [`Theme::extended_palette`] and no other
//! color value appears in this crate. The fonts are iced's defaults too: Open
//! Sans and Noto Sans Mono where installed, else what the system has.
//!
//! Rules the views follow:
//!
//! * Purple fills mark the one main action of an area, the selected tab, the
//!   user's messages and progress. Buttons beside a main action are
//!   [`secondary`]; stopping and deleting are [`danger`].
//! * Green, amber and red only report success, something that needs the user,
//!   and failure, always with words.
//! * iced's muted `text::secondary` is below the usual contrast minimum, so it
//!   is only for text the user can do without.
//! * Depth comes from the background steps, not from shadows.

use std::sync::LazyLock;

use iced::theme::Palette;
use iced::theme::palette::Pair;
use iced::widget::{button, container};
use iced::{Background, Border, Color, Theme, border};

/// Title of a pane.
pub const SECTION_TITLE: u32 = 18;
/// Sidebar items and table rows. (Messages, fields and main buttons use
/// iced's default size, 16.)
pub const LIST_ITEM: u32 = 14;
/// Compact buttons, field help, table headers and status lines.
pub const LABEL: u32 = 13;
/// Small status text and buttons inside rows.
pub const CAPTION: u32 = 12;
/// Log output, in the monospace font.
pub const CODE: u32 = 12;

/// Width of the sidebar.
pub const SIDEBAR_WIDTH: f32 = 250.0;
/// Widest content of the middle pane.
pub const CONTENT_WIDTH: f32 = 860.0;
/// Widest user message.
pub const BUBBLE_WIDTH: f32 = 640.0;
/// Thickness of a progress bar.
pub const PROGRESS_GIRTH: f32 = 6.0;

const PALETTE: Palette = Palette {
    background: Color::from_rgb8(0x1a, 0x1b, 0x26),
    text: Color::from_rgb8(0x9a, 0xa5, 0xce),
    primary: Color::from_rgb8(0xa7, 0x30, 0xdf),
    success: Color::from_rgb8(0x9e, 0xce, 0x6a),
    warning: Color::from_rgb8(0xe0, 0xaf, 0x68),
    danger: Color::from_rgb8(0xf7, 0x76, 0x8e),
};

/// The window's theme. There is only a dark one.
pub fn theme() -> Theme {
    static THEME: LazyLock<Theme> = LazyLock::new(|| Theme::custom("vkllm", PALETTE));
    THEME.clone()
}

/// A filled button that swaps to its strong step (with that step's own text
/// color) under the pointer.
fn filled(base: Pair, strong: Pair, status: button::Status) -> button::Style {
    let pair = if status == button::Status::Hovered { strong } else { base };
    let alpha = if status == button::Status::Disabled { 0.5 } else { 1.0 };
    button::Style {
        background: Some(Background::Color(pair.color.scale_alpha(alpha))),
        text_color: pair.text.scale_alpha(alpha),
        border: border::rounded(2),
        ..button::Style::default()
    }
}

/// The main action of an area.
pub fn primary(theme: &Theme, status: button::Status) -> button::Style {
    let p = theme.extended_palette().primary;
    filled(p.base, p.strong, status)
}

/// A button beside a main action.
pub fn secondary(theme: &Theme, status: button::Status) -> button::Style {
    let s = theme.extended_palette().secondary;
    filled(s.base, s.strong, status)
}

/// Stops or deletes something.
pub fn danger(theme: &Theme, status: button::Status) -> button::Style {
    let d = theme.extended_palette().danger;
    filled(d.base, d.strong, status)
}

/// A sidebar entry: filled when `selected`, else plain text.
pub fn sidebar_item(selected: bool) -> impl Fn(&Theme, button::Status) -> button::Style {
    move |theme, status| if selected { primary(theme, status) } else { button::text(theme, status) }
}

/// A text button on an [`error_banner`], in the banner's text color.
pub fn banner_button(theme: &Theme, status: button::Status) -> button::Style {
    button::Style { text_color: theme.extended_palette().danger.base.text, ..button::text(theme, status) }
}

fn surface(pair: Pair, border: Border) -> container::Style {
    container::Style {
        background: Some(Background::Color(pair.color)),
        text_color: Some(pair.text),
        border,
        ..container::Style::default()
    }
}

/// The sidebar.
pub fn sidebar(theme: &Theme) -> container::Style {
    surface(theme.extended_palette().background.weak, Border::default())
}

/// A bordered card.
pub fn card(theme: &Theme) -> container::Style {
    let b = theme.extended_palette().background;
    surface(b.weakest, border::rounded(5).width(1).color(b.weak.color))
}

/// Program output, such as the server log.
pub fn output(theme: &Theme) -> container::Style {
    surface(theme.extended_palette().background.weak, border::rounded(2))
}

/// The user's message.
pub fn bubble(theme: &Theme) -> container::Style {
    surface(theme.extended_palette().primary.base, border::rounded(2))
}

/// A failure, across the top of the middle pane.
pub fn error_banner(theme: &Theme) -> container::Style {
    surface(theme.extended_palette().danger.base, Border::default())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shades iced derives from the palette are the design system's tokens.
    #[test]
    fn derived_shades_match_the_design_system() {
        let theme = theme();
        let p = theme.extended_palette();
        let hex = |c: Color| {
            let [r, g, b, _] = c.into_rgba8();
            format!("#{r:02x}{g:02x}{b:02x}")
        };
        for (name, pair, color, text) in [
            ("background-base", p.background.base, "#1a1b26", "#9aa5ce"),
            ("background-weakest", p.background.weakest, "#202230", "#9aa5ce"),
            ("background-weak", p.background.weak, "#303249", "#b6c4fa"),
            ("background-strong", p.background.strong, "#3c3e5b", "#d2e4ff"),
            ("background-strongest", p.background.strongest, "#494b6f", "#d2e4ff"),
            ("primary-base", p.primary.base, "#a730df", "#fcf9fe"),
            ("primary-weak", p.primary.weak, "#8529b3", "#fbf9fc"),
            ("primary-strong", p.primary.strong, "#d800ff", "#34003f"),
            ("secondary-base", p.secondary.base, "#606689", "#fafafb"),
            ("secondary-strong", p.secondary.strong, "#7076a4", "#161825"),
            ("success-base", p.success.base, "#9ece6a", "#233114"),
            ("warning-base", p.warning.base, "#e0af68", "#362814"),
            ("danger-base", p.danger.base, "#f7768e", "#3d181f"),
            ("danger-strong", p.danger.strong, "#d45670", "#330f16"),
        ] {
            assert_eq!((hex(pair.color).as_str(), hex(pair.text).as_str()), (color, text), "{name}");
        }
    }
}
