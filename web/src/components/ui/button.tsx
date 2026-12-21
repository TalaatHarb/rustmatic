import { forwardRef, type ButtonHTMLAttributes } from 'react';
import { cn } from '@/lib/utils';

type Variant = 'default' | 'primary' | 'ghost' | 'outline' | 'destructive';
type Size = 'sm' | 'md' | 'icon';

const variants: Record<Variant, string> = {
  default: 'bg-muted text-foreground hover:bg-accent border border-border',
  primary: 'bg-primary text-primary-foreground hover:opacity-90',
  ghost: 'text-foreground hover:bg-accent',
  outline: 'border border-border bg-transparent hover:bg-accent',
  destructive: 'bg-destructive text-primary-foreground hover:opacity-90',
};

// Touch screens get targets of at least 40px.
const sizes: Record<Size, string> = {
  sm: 'h-7 px-2 text-xs gap-1 pointer-coarse:h-10 pointer-coarse:min-w-10 pointer-coarse:justify-center pointer-coarse:text-sm',
  md: 'h-8 px-3 text-sm gap-1.5 pointer-coarse:h-10',
  icon: 'h-7 w-7 justify-center pointer-coarse:size-10',
};

export interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: Variant;
  size?: Size;
}

/** shadcn/ui-style button. */
export const Button = forwardRef<HTMLButtonElement, ButtonProps>(function Button(
  { className, variant = 'ghost', size = 'md', type = 'button', ...props },
  ref,
) {
  return (
    <button
      ref={ref}
      type={type}
      className={cn(
        'inline-flex shrink-0 items-center rounded-md font-medium whitespace-nowrap transition-colors disabled:pointer-events-none disabled:opacity-45 [&_svg]:size-4 [&_svg]:shrink-0',
        variants[variant],
        sizes[size],
        className,
      )}
      {...props}
    />
  );
});
