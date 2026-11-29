! StratifiedGroupKFold translated from sklearn 1.6.1 model_selection/_split.py.
! Original heuristic: Jakub Wasikowski, stratified-group-k-fold-cross-validation
! (Apache-2.0). sklearn adaptations: scikit-learn developers (BSD-3-Clause).
! See LICENSES/Apache-2.0.txt, LICENSES/scikit-learn-COPYING and
! THIRD_PARTY_NOTICES.md. Modified: native Fortran typed interface, stable merge
! sorting and explicit NumPy reduction order, fscikit-learn contributors, 2026.
module sklearn_group_stratification
  use sklearn_common,only:dp,require,unique_labels,label_index
  use sklearn_resampling,only:index_split
  use sklearn_legacy_rng,only:legacy_random_state
  use sklearn_boosting_loss,only:numpy_sum=>boosting_sum
  implicit none
  private
  public::stratified_group_kfold
  type::stratified_group_kfold
    integer::n_splits=5,random_state=0
    logical::shuffle=.false.
  contains
    procedure::split=>stratified_group_split
    procedure::get_n_splits=>split_count
  end type
contains
  integer function split_count(self) result(n)
    class(stratified_group_kfold),intent(in)::self
    n=self%n_splits
  end function
  real(dp) function deviation(values,contiguous_axis) result(value)
    real(dp),intent(in)::values(:)
    logical,intent(in)::contiguous_axis
    real(dp)::mean,total,terms(size(values))
    integer::i
    if(contiguous_axis)then
      mean=numpy_sum(values)/size(values)
    else
      total=0
      do i=1,size(values)
        total=total+values(i)
      end do
      mean=total/size(values)
    end if
    terms=(values-mean)**2
    if(contiguous_axis)then
      total=numpy_sum(terms)
    else
      total=0
      do i=1,size(values)
        total=total+terms(i)
      end do
    end if
    value=sqrt(total/size(values))
  end function
  function descending_stable(values) result(order)
    real(dp),intent(in)::values(:)
    integer::order(size(values)),work(size(values)),n,width,start,mid,last,left,right,k
    n=size(values);order=[(k,k=1,n)];width=1
    do while(width<n)
      start=1
      do while(start<=n)
        mid=start+min(width,n-start+1)-1;last=mid+min(width,n-mid);left=start;right=mid+1
        do k=start,last
          if(left>mid)then
            work(k)=order(right);right=right+1
          else if(right>last)then
            work(k)=order(left);left=left+1
          else if(values(order(right))>values(order(left)))then
            work(k)=order(right);right=right+1
          else
            work(k)=order(left);left=left+1
          end if
        end do
        start=last+1
      end do
      order=work
      if(width>n/2)exit
      width=width*2
    end do
  end function
  function stratified_group_split(self,y,groups,rare_class_warning) result(folds)
    class(stratified_group_kfold),intent(in)::self
    integer,intent(in)::y(:),groups(:)
    logical,optional,intent(out)::rare_class_warning
    type(index_split),allocatable::folds(:)
    type(legacy_random_state)::rng
    integer,allocatable::classes(:),group_labels(:),group_ids(:),class_counts(:),order(:),assignment(:),ids(:)
    real(dp),allocatable::group_counts(:,:),fold_counts(:,:),variance(:),std_classes(:),ratios(:),row(:)
    integer::n,k,c,g,ng,i,j,f,best_fold,load,min_load,selected
    real(dp)::evaluation,best_evaluation
    n=size(y);k=self%n_splits
    call require(k>=2,'StratifiedGroupKFold n_splits must be at least 2')
    call require(n>=k,'StratifiedGroupKFold n_splits exceeds sample count')
    call require(size(groups)==n,'StratifiedGroupKFold group length mismatch')
    classes=unique_labels(y);group_labels=unique_labels(groups);c=size(classes);ng=size(group_labels)
    allocate(class_counts(c),group_ids(n),group_counts(ng,c),fold_counts(k,c),variance(ng),std_classes(c),ratios(k))
    do j=1,c
      class_counts(j)=count(y==classes(j))
    end do
    call require(.not.all(k>class_counts),'StratifiedGroupKFold n_splits exceeds every class count')
    if(present(rare_class_warning))rare_class_warning=k>minval(class_counts)
    group_counts=0;fold_counts=0
    do i=1,n
      g=label_index(group_labels,groups(i));j=label_index(classes,y(i));group_ids(i)=g
      group_counts(g,j)=group_counts(g,j)+1
    end do
    if(self%shuffle)then
      call rng%seed(self%random_state)
      do i=ng,2,-1
        j=rng%integer_index(i);row=group_counts(i,:)
        group_counts(i,:)=group_counts(j,:);group_counts(j,:)=row
      end do
    end if
    ! Source 1.6.1 shuffles count rows without permuting original group IDs.
    ! Retain that observable behavior rather than silently correcting it.
    do i=1,ng
      variance(i)=deviation(group_counts(i,:),.true.)
    end do
    order=descending_stable(variance);allocate(assignment(ng));assignment=0
    do selected=1,ng
      g=order(selected);best_fold=0;best_evaluation=0;min_load=huge(0)
      do f=1,k
        fold_counts(f,:)=fold_counts(f,:)+group_counts(g,:)
        do j=1,c
          ratios=fold_counts(:,j)/class_counts(j)
          std_classes(j)=deviation(ratios,c==1)
        end do
        fold_counts(f,:)=fold_counts(f,:)-group_counts(g,:)
        evaluation=numpy_sum(std_classes)/c;load=int(numpy_sum(fold_counts(f,:)))
        if(best_fold==0)then
          best_fold=f;best_evaluation=evaluation;min_load=load
        else if(evaluation<best_evaluation.or. &
            abs(evaluation-best_evaluation)<=1.e-8_dp+1.e-5_dp*abs(best_evaluation).and.load<min_load)then
          best_fold=f;best_evaluation=evaluation;min_load=load
        end if
      end do
      fold_counts(best_fold,:)=fold_counts(best_fold,:)+group_counts(g,:);assignment(g)=best_fold
    end do
    allocate(folds(k));ids=[(i,i=1,n)]
    do f=1,k
      folds(f)%test=pack(ids,assignment(group_ids)==f);folds(f)%train=pack(ids,assignment(group_ids)/=f)
    end do
  end function
end module
