/**
 * The exhibit label — a short, always-visible guide to what the visitor
 * is watching. This lab's visual language (colored decision fields,
 * loss sparklines) is not self-evident, so the explanation lives in the
 * page itself, not only in the README.
 */
export function Brief() {
  return (
    <section className="rounded-lg border border-edge bg-surface p-3 font-mono text-xs leading-relaxed text-slate-300">
      <h2 className="mb-2 text-mute">What are you looking at</h2>
      <p>
        The dots are the data: two classes woven into one spiral — <span className="text-[#5eead4]">teal</span> is
        class 0, <span className="text-[#f472b6]">pink</span> is class 1. Every lane below is a different-sized
        network, and they all train on the <em>same</em> points with the <em>same</em> optimizer, learning rate,
        and step budget. The only variable from lane to lane is the shape of the model.
      </p>
      <ul className="mt-2 space-y-1">
        <li>
          <span className="text-accent">▸ The field</span> is that network&apos;s live map of the square: every
          pixel is fed through it and colored by what it predicts. The border between the colors is the decision
          boundary it has learned — watch it deform.
        </li>
        <li>
          <span className="text-accent">▸ A dot on the wrong color</span> is a mistake. As a net learns, those
          dots get swallowed by the right region.
        </li>
        <li>
          <span className="text-accent">▸ The sparkline</span> is the error of the latest mini-batch. The dashed
          line is ln 2 — where a net that answers everything with a coin flip sits.
        </li>
      </ul>
      <p className="mt-2">
        <span className="text-slate-100">The lesson:</span> you cannot separate a spiral with a straight line, so
        the 3-parameter net plateaus near 65% no matter how long it trains. The wall is the model, not the
        training — depth and width let a net <em>draw curves</em>, and that is what the deep lanes exploit.
        (Try the moons dataset for the control experiment.)
      </p>
      <details className="mt-3 border-t border-edge pt-2">
        <summary className="cursor-pointer select-none text-slate-100">Why does this matter?</summary>
        <div className="mt-2 space-y-2">
          <p>
            This spiral is a miniature of how machine learning works in general. &ldquo;Is this email spam?&rdquo;
            &ldquo;Will this patient&apos;s heart fail?&rdquo; &ldquo;Is there a cat in this photo?&rdquo; — none of
            these has a simple rule: no single measurement decides the answer; the pattern lives in the{' '}
            <em>combination</em>. The only difference between this toy and a production system is how many
            dimensions the pattern has.
          </p>
          <p>
            The principle that transfers: you cannot get out of a model more than it can represent. A model that
            cannot draw the shape of the answer will never find it — no amount of extra training, and no cleverer
            optimizer, will change that. That is the entire reason modern AI is built from layers of tiny
            decisions, and why the largest models are so large: not because big is fashionable, but because the
            patterns are that complicated.
          </p>
          <p>
            Everything on this page is a live computation. The fields are real forward passes through networks
            written from scratch in the linked repository — no prebaked animation, no library — with the math
            unit-tested, and any exact state shareable via a URL.
          </p>
        </div>
      </details>
    </section>
  )
}
