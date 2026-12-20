import { ButtonLink, Page } from "@/shared/ui";
import { paths } from "@/shared/lib/routes";

/** Routes that exist so links never 404, built in later stages (docs/12-build-plan.md). */
function Planned({ title, stage }: { title: string; stage: string }) {
  return (
    <Page title={title} lead={`Trang này được dựng ở chặng ${stage}.`} narrow>
      <div>
        <ButtonLink to={paths.roadmap}>Về lộ trình</ButtonLink>
      </div>
    </Page>
  );
}

export function LabPlaceholder() {
  return <Planned title="Lab" stage="F2" />;
}
