! Shared sklearn 1.6.1 KFold/StratifiedKFold implementation (BSD-3-Clause).
! See THIRD_PARTY_NOTICES.md and LICENSES/scikit-learn-COPYING.
module sklearn_fold_splitters
  use sklearn_common,only:dp,require,unique_labels
  use sklearn_resampling,only:index_split,repeated_kfold,repeated_stratified_kfold
  implicit none
  private
  public::kfold,stratified_kfold
  type :: kfold
    integer :: n_splits=5,random_state=0
    logical :: shuffle=.false.
  contains
    procedure :: split=>kfold_split
    procedure :: get_n_splits=>kfold_count
  end type
  type :: stratified_kfold
    integer :: n_splits=5,random_state=0
    logical :: shuffle=.false.
  contains
    procedure :: split=>stratified_split
    procedure :: get_n_splits=>stratified_count
  end type
contains
  integer function kfold_count(self) result(n)
    class(kfold),intent(in)::self
    n=self%n_splits
  end function
  integer function stratified_count(self) result(n)
    class(stratified_kfold),intent(in)::self
    n=self%n_splits
  end function
  function kfold_split(self,n_samples) result(folds)
    class(kfold), intent(in) :: self
    integer, intent(in) :: n_samples
    type(index_split), allocatable :: folds(:)
    type(repeated_kfold)::seeded
    integer :: i,first,last,width,n
    integer, allocatable :: order(:)
    n=self%n_splits; call require(n>=2.and.n<=n_samples,'invalid KFold n_splits')
    if(self%shuffle)then
      seeded%n_splits=n;seeded%n_repeats=1;seeded%random_state=self%random_state
      folds=seeded%split(n_samples);return
    end if
    allocate(folds(n)); order=[(i,i=1,n_samples)]
    first=1
    do i=1,n
      width=n_samples/n+merge(1,0,i<=mod(n_samples,n)); last=first+width-1
      folds(i)%test=order(first:last); folds(i)%train=[order(:first-1),order(last+1:)]
      first=last+1
    end do
  end function
  function stratified_split(self,y,rare_class_warning) result(folds)
    class(stratified_kfold), intent(in) :: self
    integer, intent(in) :: y(:)
    logical,optional,intent(out)::rare_class_warning
    type(index_split), allocatable :: folds(:)
    type(repeated_stratified_kfold)::seeded
    integer, allocatable :: classes(:),members(:),assignment(:),counts(:),allocation(:,:)
    integer :: c,i,j,n,k,offset,position,temp
    n=self%n_splits; call require(n>=2.and.n<=size(y),'invalid stratified n_splits')
    classes=unique_labels(y); k=size(classes)
    ! Source encodes classes by first appearance, including unshuffled mode.
    do i=2,k
      temp=classes(i);j=i-1
      do while(j>=1)
        if(findloc(y,classes(j),dim=1)<findloc(y,temp,dim=1))exit
        classes(j+1)=classes(j);j=j-1
      end do
      classes(j+1)=temp
    end do
    counts=[(count(y==classes(c)),c=1,k)]
    call require(any(counts>=n),'stratified n_splits exceeds every class count')
    if(present(rare_class_warning))rare_class_warning=n>minval(counts)
    if(self%shuffle)then
      seeded%n_splits=n;seeded%n_repeats=1;seeded%random_state=self%random_state
      folds=seeded%split(y);return
    end if
    allocate(folds(n),assignment(size(y)),allocation(n,k)); allocation=0
    offset=0
    do c=1,k
      do i=1,count(y==classes(c))
        j=1+mod(offset+i-1,n); allocation(j,c)=allocation(j,c)+1
      end do
      offset=offset+count(y==classes(c))
    end do
    do c=1,k
      members=pack([(i,i=1,size(y))],y==classes(c))
      position=1
      do j=1,n
        assignment(members(position:position+allocation(j,c)-1))=j
        position=position+allocation(j,c)
      end do
    end do
    do i=1,n
      folds(i)%test=pack([(j,j=1,size(y))],assignment==i)
      folds(i)%train=pack([(j,j=1,size(y))],assignment/=i)
    end do
  end function
end module
