! Binary ranking, calibration and Brier contracts: sklearn 1.6.1
! metrics/_ranking.py, metrics/_classification.py, calibration.py (BSD-3-Clause).
! NumPy 2.2.6 pairwise sums and percentile interpolation (BSD-3-Clause).
! Complete upstream notices: THIRD_PARTY_NOTICES.md and LICENSES/.
module sklearn_ranking
  use sklearn_common, only: dp,require
  use sklearn_common, only: unique_labels,label_index
  use sklearn_ieee_math,only:ieee_difference,ieee_product,ieee_quotient,ieee_total
  use, intrinsic :: iso_fortran_env, only: int64
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite,ieee_is_nan,ieee_value,ieee_quiet_nan,ieee_positive_inf
  implicit none
  private
  public :: roc_curve,precision_recall_curve,det_curve,auc,roc_auc_score,average_precision_score
  public :: calibration_curve,brier_score_loss
  public :: stable_order ! Internal shared stable merge-sort; not reexported by sklearn.
  public :: roc_auc_score_raw,average_precision_score_raw
  interface roc_auc_score
    module procedure roc_auc_score,roc_auc_multiclass,roc_auc_multilabel
  end interface
  interface roc_auc_score_raw
    module procedure roc_auc_score_raw,roc_auc_multilabel_raw
  end interface
  interface average_precision_score
    module procedure average_precision_score,average_precision_multilabel,average_precision_multiclass
  end interface
  interface average_precision_score_raw
    module procedure average_precision_score_raw,average_precision_multiclass_raw
  end interface
contains
  function ranking_classes(y) result(classes)
    integer,intent(in)::y(:)
    integer,allocatable::classes(:),order(:),work(:)
    integer::i,n,last
    call require(size(y)>0,'ranking target labels must be nonempty')
    ! Native default integers are represented exactly by real(dp).
    order=stable_order(real(y,dp));allocate(work(size(y)))
    n=1;last=y(order(1));work(1)=last
    do i=2,size(y)
      if(y(order(i))==last) cycle
      last=y(order(i));n=n+1;work(n)=last
    end do
    classes=work(:n)
  end function
  function multiclass_precision_values(y,scores,average,pos_label,sample_weight) result(values)
    integer,intent(in)::y(:)
    real(dp),intent(in)::scores(:,:)
    character(*),optional,intent(in)::average
    integer,optional,intent(in)::pos_label
    real(dp),optional,intent(in)::sample_weight(:)
    real(dp),allocatable::values(:)
    integer,allocatable::classes(:),indicator(:,:)
    integer::j
    call require(size(y)>0.and.size(y)==size(scores,1).and.size(scores,2)>0, &
      'average precision target/score rows differ or axes are empty')
    call require(all(ieee_is_finite(scores)),'average precision scores must be finite')
    if(present(average)) call require(average=='macro'.or.average=='weighted'.or.average=='micro'.or. &
      average=='samples'.or.average=='none','invalid average precision average')
    classes=ranking_classes(y)
    if(size(classes)<=2) then
      call require(size(scores,2)==1,'binary average precision requires one score column')
      values=[average_precision_score(y,scores(:,1),pos_label=pos_label,sample_weight=sample_weight)]
      return
    end if
    if(present(pos_label)) call require(pos_label==1,'multiclass AP requires positive label 1')
    allocate(indicator(size(y),size(classes)))
    do j=1,size(classes)
      indicator(:,j)=merge(1,0,y==classes(j))
    end do
    values=multilabel_scores(indicator,scores,average,sample_weight,precision=.true.)
  end function
  real(dp) function average_precision_multiclass(y,scores,average,pos_label,sample_weight,raw_values) result(value)
    integer,intent(in)::y(:)
    real(dp),intent(in)::scores(:,:)
    character(*),optional,intent(in)::average
    integer,optional,intent(in)::pos_label
    real(dp),optional,intent(in)::sample_weight(:)
    real(dp),optional,allocatable,intent(out)::raw_values(:)
    real(dp),allocatable::values(:)
    values=multiclass_precision_values(y,scores,average,pos_label,sample_weight)
    value=values(1);if(present(raw_values)) raw_values=values
  end function
  function average_precision_multiclass_raw(y,scores,sample_weight,pos_label) result(values)
    integer,intent(in)::y(:)
    real(dp),intent(in)::scores(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    integer,optional,intent(in)::pos_label
    real(dp),allocatable::values(:)
    values=multiclass_precision_values(y,scores,'none',pos_label,sample_weight)
  end function
  real(dp) function label_binary_auc(y,scores,sample_weight,max_fpr) result(value)
    integer,intent(in)::y(:)
    real(dp),intent(in)::scores(:)
    real(dp),optional,intent(in)::sample_weight(:),max_fpr
    integer,allocatable::active(:)
    real(dp),allocatable::w(:)
    integer::i
    ! Source's inner binary AUC returns NaN before checking weights or labels
    ! when the original target is constant. It does not binarize ML columns.
    value=undefined()
    if(label_count(y)==1) return
    w=sample_weights(size(y),sample_weight)
    active=pack([(i,i=1,size(y))],w/=0)
    call require(size(active)>0,'multilabel ROC AUC needs nonzero-weight observations')
    call require(all(y(active)==0.or.y(active)==1).or.all(y(active)==-1.or.y(active)==1), &
      'multilabel ROC AUC cannot infer positive label from this column')
    value=roc_auc_score(merge(1,0,y==1),scores,pos_label=1,sample_weight=sample_weight,max_fpr=max_fpr)
  end function
  function multilabel_scores(y,scores,average,sample_weight,max_fpr,precision) result(values)
    integer,intent(in)::y(:,:)
    real(dp),intent(in)::scores(:,:)
    character(*),optional,intent(in)::average
    real(dp),optional,intent(in)::sample_weight(:),max_fpr
    logical,intent(in)::precision
    real(dp),allocatable::values(:),w(:),support(:),flat(:),flatw(:),average_weight(:)
    integer,allocatable::flatlabels(:)
    character(:),allocatable::avg
    real(dp)::value
    integer::n,k,ks,i,j,index_,first,second
    n=size(y,1);k=size(y,2);ks=size(scores,2)
    call require(n>0.and.k>0.and.ks>0.and.size(scores,1)==n,'multilabel ranking row counts differ or axes are empty')
    call require(all(ieee_is_finite(scores)),'multilabel ranking scores must be finite')
    avg='macro';if(present(average)) avg=average
    call require(avg=='macro'.or.avg=='weighted'.or.avg=='micro'.or.avg=='samples'.or.avg=='none', &
      'invalid multilabel ranking average')
    if(present(max_fpr)) then
      call require(ieee_is_finite(max_fpr),'max_fpr must be finite')
      call require(max_fpr>0.and.max_fpr<=1,'max_fpr must be in (0,1]')
    end if
    if(k==1) then
      call require(ks==1,'binary matrix ranking requires a single score column')
      if(precision) then
        values=[average_precision_score(y(:,1),scores(:,1),sample_weight=sample_weight)]
      else
        values=[roc_auc_score(y(:,1),scores(:,1),sample_weight=sample_weight,max_fpr=max_fpr)]
      end if
      return
    end if
    first=y(1,1);second=first
    do j=1,k
      do i=1,n
        if(y(i,j)==first.or.y(i,j)==second) cycle
        call require(second==first,'ranking requires multilabel indicators rather than multiclass multioutput')
        second=y(i,j)
      end do
    end do
    allocate(w(n));w=1
    if(present(sample_weight)) then
      call require(size(sample_weight)==n,'multilabel ranking weight length differs')
      w=sample_weight
    end if
    if(avg=='weighted') then
      allocate(support(k))
      do j=1,k
        ! Source support uses numeric indicator values, not y==1.
        support(j)=0
        do i=1,n
          support(j)=ieee_difference(support(j),-ieee_product(real(y(i,j),dp),w(i)))
        end do
      end do
      value=quiet_sum(support)
      if(ieee_is_finite(value)) then
        if(abs(value)<=1.e-8_dp) then
          values=[0._dp];return
        end if
      end if
    end if
    if(avg=='micro') then
      if(.not.precision.and.first==second) then
        values=[undefined()];return
      end if
      call require(ks==k,'micro ranking flattened target and score sizes differ')
      call require(n<=huge(1)/k,'multilabel ranking flattened size exceeds native range')
      allocate(flatlabels(n*k),flat(n*k),flatw(n*k));index_=0
      do i=1,n
        do j=1,k
          index_=index_+1;flatlabels(index_)=y(i,j);flat(index_)=scores(i,j);flatw(index_)=w(i)
        end do
      end do
      if(precision) then
        values=[average_precision_score(merge(1,0,flatlabels==1),flat,sample_weight=flatw)]
      else
        values=[label_binary_auc(flatlabels,flat,sample_weight=flatw,max_fpr=max_fpr)]
      end if
      return
    else if(avg=='samples') then
      allocate(values(n))
      do i=1,n
        if(precision) then
          values(i)=average_precision_score(merge(1,0,y(i,:)==1),scores(i,:))
        else
          values(i)=label_binary_auc(y(i,:),scores(i,:),max_fpr=max_fpr)
        end if
      end do
      if(present(sample_weight)) average_weight=w
    else
      call require(ks<=k,'ranking response has more columns than its target')
      if(avg=='weighted') call require(ks==k,'weighted ranking score/support sizes differ')
      allocate(values(ks))
      do j=1,ks
        if(precision) then
          values(j)=average_precision_score(merge(1,0,y(:,j)==1),scores(:,j),sample_weight=sample_weight)
        else
          values(j)=label_binary_auc(y(:,j),scores(:,j),sample_weight=sample_weight,max_fpr=max_fpr)
        end if
      end do
      if(avg=='weighted') average_weight=support
    end if
    if(avg=='none') return
    if(allocated(average_weight)) then
      where(average_weight==0) values=0
      value=score_average(values,average_weight)
    else
      value=score_average(values)
    end if
    deallocate(values);values=[value]
  end function
  real(dp) function roc_auc_multilabel(y,scores,average,sample_weight,max_fpr,multi_class,labels,raw_values) result(value)
    integer,intent(in)::y(:,:)
    real(dp),intent(in)::scores(:,:)
    character(*),optional,intent(in)::average,multi_class
    real(dp),optional,intent(in)::sample_weight(:),max_fpr
    integer,optional,intent(in)::labels(:)
    real(dp),optional,allocatable,intent(out)::raw_values(:)
    real(dp),allocatable::values(:)
    if(present(multi_class)) call require(multi_class=='raise'.or.multi_class=='ovr'.or.multi_class=='ovo', &
      'invalid ROC AUC multi_class')
    if(size(y,2)==1) then
      if(present(multi_class)) then
        if(multi_class=='ovo'.and.size(scores,2)>2.and.size(y,1)>0) &
          call require(label_count(y(:,1))==1,'Source OVO indexing rejects a column target with multiple classes')
      end if
      values=multiclass_scores(y(:,1),scores,multi_class,average,sample_weight,labels,max_fpr)
    else
      values=multilabel_scores(y,scores,average,sample_weight,max_fpr,.false.)
    end if
    value=values(1);if(present(raw_values)) raw_values=values
  end function
  function roc_auc_multilabel_raw(y,scores,sample_weight,max_fpr,multi_class,labels) result(values)
    integer,intent(in)::y(:,:)
    real(dp),intent(in)::scores(:,:)
    real(dp),optional,intent(in)::sample_weight(:),max_fpr
    character(*),optional,intent(in)::multi_class
    integer,optional,intent(in)::labels(:)
    real(dp),allocatable::values(:)
    if(present(multi_class)) call require(multi_class=='raise'.or.multi_class=='ovr'.or.multi_class=='ovo', &
      'invalid ROC AUC multi_class')
    if(size(y,2)==1) then
      if(present(multi_class)) then
        if(multi_class=='ovo'.and.size(scores,2)>2.and.size(y,1)>0) &
          call require(label_count(y(:,1))==1,'Source OVO indexing rejects a column target with multiple classes')
      end if
      values=multiclass_scores(y(:,1),scores,multi_class,'none',sample_weight,labels,max_fpr)
    else
      values=multilabel_scores(y,scores,'none',sample_weight,max_fpr,.false.)
    end if
  end function
  real(dp) function average_precision_multilabel(y,scores,average,pos_label,sample_weight,raw_values) result(value)
    integer,intent(in)::y(:,:)
    real(dp),intent(in)::scores(:,:)
    character(*),optional,intent(in)::average
    integer,optional,intent(in)::pos_label
    real(dp),optional,intent(in)::sample_weight(:)
    real(dp),optional,allocatable,intent(out)::raw_values(:)
    real(dp),allocatable::values(:)
    call require(size(y,1)>0.and.size(y,2)>0.and.size(scores,2)>0.and.size(y,1)==size(scores,1), &
      'average precision target/score rows differ or axes are empty')
    call require(all(ieee_is_finite(scores)),'average precision scores must be finite')
    if(present(average)) call require(average=='macro'.or.average=='micro'.or.average=='weighted'.or. &
      average=='samples'.or.average=='none','invalid average precision average')
    if(size(y,2)==1) then
      values=multiclass_precision_values(y(:,1),scores,average,pos_label,sample_weight)
      value=values(1);if(present(raw_values)) raw_values=values
      return
    end if
    if(present(pos_label)) call require(pos_label==1,'multilabel AP requires positive label 1')
    values=multilabel_scores(y,scores,average,sample_weight,precision=.true.)
    value=values(1);if(present(raw_values)) raw_values=values
  end function
  function average_precision_score_raw(y,scores,sample_weight,pos_label) result(values)
    integer,intent(in)::y(:,:)
    real(dp),intent(in)::scores(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    integer,optional,intent(in)::pos_label
    real(dp),allocatable::values(:)
    real(dp)::value
    value=average_precision_multilabel(y,scores,'none',pos_label,sample_weight,values)
  end function
  recursive real(dp) function quiet_sum(a) result(value)
    real(dp),intent(in)::a(:)
    real(dp)::r(8),left,right
    integer::n,i,j,whole,split
    n=size(a);value=-0._dp
    if(n<8) then
      do i=1,n
        value=ieee_difference(value,-a(i))
      end do
    else if(n<=128) then
      r=a(:8);whole=n-mod(n,8)
      do i=9,whole,8
        do j=1,8
          r(j)=ieee_difference(r(j),-a(i+j-1))
        end do
      end do
      left=ieee_difference(ieee_difference(r(1),-r(2)),-ieee_difference(r(3),-r(4)))
      right=ieee_difference(ieee_difference(r(5),-r(6)),-ieee_difference(r(7),-r(8)))
      value=ieee_difference(left,-right)
      do i=whole+1,n
        value=ieee_difference(value,-a(i))
      end do
    else
      split=n/2;split=split-mod(split,8)
      value=ieee_difference(quiet_sum(a(:split)),-quiet_sum(a(split+1:)))
    end if
    if(value==0) value=0._dp
  end function
  real(dp) function score_average(values,weights) result(value)
    real(dp),intent(in)::values(:)
    real(dp),optional,intent(in)::weights(:)
    real(dp)::terms(size(values)),total
    integer::i
    if(present(weights)) then
      total=quiet_sum(weights)
      call require(total/=0,'ROC AUC averaging weights sum to zero')
      do i=1,size(values)
        terms(i)=ieee_product(values(i),weights(i))
      end do
      value=ieee_quotient(quiet_sum(terms),total)
    else
      value=ieee_quotient(quiet_sum(values),real(size(values),dp))
    end if
  end function
  function multiclass_scores(y,scores,multi_class,average,sample_weight,labels,max_fpr) result(values)
    integer,intent(in)::y(:)
    real(dp),intent(in)::scores(:,:)
    character(*),optional,intent(in)::multi_class,average
    real(dp),optional,intent(in)::sample_weight(:),max_fpr
    integer,optional,intent(in)::labels(:)
    real(dp),allocatable::values(:),support(:),pairs(:),prevalence(:),w(:),flat(:),flatw(:)
    integer,allocatable::classes(:),observed(:),binary(:),flatlabels(:)
    logical,allocatable::mask(:)
    character(:),allocatable::method,avg
    integer::i,j,k,n,a,b,np,index_,position
    integer(int64)::pair_count
    real(dp)::total,first,second
    n=size(y);k=size(scores,2)
    call require(n>0.and.size(scores,1)==n.and.k>0,'invalid multiclass ROC AUC shapes')
    call require(all(ieee_is_finite(scores)),'ROC AUC scores must be finite')
    observed=ranking_classes(y)
    method='raise';if(present(multi_class)) method=multi_class
    avg='macro';if(present(average)) avg=average
    call require(method=='raise'.or.method=='ovo'.or.method=='ovr','invalid ROC AUC multi_class')
    call require(avg=='macro'.or.avg=='weighted'.or.avg=='micro'.or.avg=='samples'.or.avg=='none', &
      'invalid ROC AUC average')
    ! Source treats a single score column as binary, ignoring multiclass kwargs.
    if(size(observed)<=2.and.k<=2) then
      if(size(observed)==1) then
        if(present(max_fpr)) then
          call require(ieee_is_finite(max_fpr),'max_fpr must be finite')
          call require(max_fpr>0.and.max_fpr<=1,'max_fpr must be in (0,1]')
        end if
        values=[undefined()];return
      end if
      call require(k==1,'binary ROC AUC requires one score column')
      values=[roc_auc_score(y,scores(:,1),sample_weight=sample_weight,max_fpr=max_fpr)]
      return
    end if
    if(present(max_fpr)) call require(max_fpr==1,'partial multiclass ROC AUC is unavailable')
    call require(method=='ovo'.or.method=='ovr','multiclass ROC AUC requires ovo or ovr')
    call require(avg=='macro'.or.avg=='weighted'.or.(method=='ovr'.and.(avg=='micro'.or.avg=='none')), &
      'unsupported multiclass ROC AUC average')
    do i=1,n
      total=quiet_sum(scores(i,:))
      call require(ieee_is_finite(total),'multiclass ROC AUC probabilities must sum to one')
      call require(abs(ieee_difference(1._dp,total))<=1.e-8_dp+1.e-5_dp*abs(total), &
        'multiclass ROC AUC probabilities must sum to one')
    end do
    classes=observed
    if(present(labels)) then
      classes=ranking_classes(labels)
      call require(size(classes)==size(labels),'ROC AUC labels must be unique')
      call require(all(classes==labels),'ROC AUC labels must be ordered')
    end if
    call require(size(classes)==k,'ROC AUC probability columns must match labels')
    do i=1,n
      call require(label_index(classes,y(i))>0,'ROC AUC target is absent from labels')
    end do
    if(method=='ovo') then
      call require(.not.present(sample_weight),'one-vs-one ROC AUC rejects sample_weight')
      pair_count=int(size(observed),int64)*int(size(observed)-1,int64)/2
      call require(pair_count<=huge(1),'OVO ROC AUC pair count exceeds native range')
      np=int(pair_count)
      allocate(pairs(np),prevalence(np));index_=0
      do a=1,size(observed)
        do b=a+1,size(observed)
          index_=index_+1;mask=y==observed(a).or.y==observed(b)
          binary=pack(merge(1,0,y==observed(a)),mask)
          position=label_index(classes,observed(a))
          first=roc_auc_score(binary,pack(scores(:,position),mask))
          position=label_index(classes,observed(b))
          second=roc_auc_score(1-binary,pack(scores(:,position),mask))
          pairs(index_)=ieee_difference(first,-second)/2
          prevalence(index_)=real(count(mask),dp)/real(n,dp)
        end do
      end do
      if(avg=='weighted') then
        values=[score_average(pairs,prevalence)]
      else
        values=[score_average(pairs)]
      end if
      return
    end if
    w=sample_weights(n,sample_weight)
    if(avg=='micro') then
      call require(n<=huge(1)/k,'micro ROC AUC flattened size exceeds native range')
      allocate(flat(n*k),flatlabels(n*k),flatw(n*k));index_=0
      do i=1,n
        do j=1,k
          index_=index_+1;flat(index_)=scores(i,j)
          flatlabels(index_)=merge(1,0,y(i)==classes(j));flatw(index_)=w(i)
        end do
      end do
      if(present(sample_weight)) then
        values=[roc_auc_score(flatlabels,flat,sample_weight=flatw)]
      else
        values=[roc_auc_score(flatlabels,flat)]
      end if
      return
    end if
    allocate(values(k),support(k))
    do j=1,k
      ! NumPy's C-order axis-zero support accumulation is sequential.
      support(j)=ieee_total(merge(w,0._dp,y==classes(j)))
    end do
    if(avg=='weighted') then
      if(abs(quiet_sum(support))<=1.e-8_dp) then
        deallocate(values);values=[0._dp];return
      end if
    end if
    do j=1,k
      binary=merge(1,0,y==classes(j))
      values(j)=roc_auc_score(binary,scores(:,j),sample_weight=sample_weight)
    end do
    select case(avg)
    case('macro');total=score_average(values);deallocate(values);values=[total]
    case('weighted')
      where(support==0) values=0
      total=score_average(values,support);deallocate(values);values=[total]
    end select
  end function
  real(dp) function roc_auc_multiclass(y,scores,average,sample_weight,max_fpr,multi_class,labels,raw_values) result(area)
    integer,intent(in)::y(:)
    real(dp),intent(in)::scores(:,:)
    character(*),optional,intent(in)::average,multi_class
    real(dp),optional,intent(in)::sample_weight(:),max_fpr
    integer,optional,intent(in)::labels(:)
    real(dp),optional,allocatable,intent(out)::raw_values(:)
    real(dp),allocatable::values(:)
    values=multiclass_scores(y,scores,multi_class,average,sample_weight,labels,max_fpr)
    area=values(1)
    if(present(raw_values)) raw_values=values
  end function
  function roc_auc_score_raw(y,scores,sample_weight,multi_class,labels,max_fpr) result(values)
    integer,intent(in)::y(:)
    real(dp),intent(in)::scores(:,:)
    real(dp),optional,intent(in)::sample_weight(:),max_fpr
    character(*),optional,intent(in)::multi_class
    integer,optional,intent(in)::labels(:)
    real(dp),allocatable::values(:)
    values=multiclass_scores(y,scores,multi_class,'none',sample_weight,labels,max_fpr)
  end function
  real(dp) function undefined() result(value)
    value=ieee_value(1._dp,ieee_quiet_nan)
  end function
  elemental real(dp) function ratio(a,b) result(value)
    real(dp), intent(in) :: a,b
    if(b==0) then
      value=ieee_value(1._dp,ieee_quiet_nan)
      if(a/=0) value=sign(ieee_value(1._dp,ieee_positive_inf),a)*sign(1._dp,b)
    else if(abs(b)<1) then
      if(abs(a)>huge(1._dp)*abs(b)) then
        value=sign(ieee_value(1._dp,ieee_positive_inf),a)*sign(1._dp,b)
      else
        value=a/b
      end if
    else
      value=a/b
    end if
  end function
  recursive real(dp) function pair_sum(values) result(total)
    real(dp), intent(in) :: values(:)
    real(dp) :: partial(8)
    integer :: n,i,whole,split
    n=size(values)
    if(n<8) then
      total=-0._dp
      do i=1,n
        total=total+values(i)
      end do
    else if(n<=128) then
      partial=values(:8); whole=n-mod(n,8)
      do i=9,whole,8
        partial=partial+values(i:i+7)
      end do
      total=((partial(1)+partial(2))+(partial(3)+partial(4))) &
        +((partial(5)+partial(6))+(partial(7)+partial(8)))
      do i=whole+1,n
        total=total+values(i)
      end do
    else
      split=n/2; split=split-mod(split,8)
      total=pair_sum(values(:split))+pair_sum(values(split+1:))
    end if
  end function
  function stable_order(values) result(order)
    real(dp), intent(in) :: values(:)
    integer :: order(size(values)),work(size(values)),n,width,left,middle,right,i,j,out
    n=size(values); order=[(i,i=1,n)]; width=1
    do while(width<n)
      left=1
      do while(left<=n)
        middle=left-1+min(width,n-left+1); right=middle+min(width,n-middle)
        i=left; j=middle+1; out=left
        do while(i<=middle.and.j<=right)
          if(values(order(i))<=values(order(j))) then
            work(out)=order(i); i=i+1
          else
            work(out)=order(j); j=j+1
          end if
          out=out+1
        end do
        do while(i<=middle)
          work(out)=order(i); i=i+1; out=out+1
        end do
        do while(j<=right)
          work(out)=order(j); j=j+1; out=out+1
        end do
        left=right+1
      end do
      order=work
      if(width>n/2) exit
      width=2*width
    end do
  end function
  integer function label_count(y) result(classes)
    integer, intent(in) :: y(:)
    integer :: i,first,second
    classes=1; first=y(1); second=first
    do i=2,size(y)
      if(y(i)==first.or.y(i)==second) cycle
      if(classes==2) then
        classes=3; return
      end if
      second=y(i); classes=2
    end do
  end function
  integer function positive_label(y,pos_label) result(pos)
    integer, intent(in) :: y(:)
    integer, intent(in), optional :: pos_label
    pos=1
    if(present(pos_label)) then
      pos=pos_label; return
    end if
    call require(all(y==0.or.y==1).or.all(y==-1.or.y==1),'ranking requires an explicit positive label')
  end function
  subroutine check_vectors(y,scores)
    integer, intent(in) :: y(:)
    real(dp), intent(in) :: scores(:)
    call require(size(y,kind=int64)<huge(1),'ranking sample count exceeds native index range')
    call require(size(y)>0.and.size(y)==size(scores),'ranking sample count mismatch or empty input')
    call require(all(ieee_is_finite(scores)),'ranking scores must be finite')
  end subroutine
  function sample_weights(n,sample_weight) result(weights)
    integer, intent(in) :: n
    real(dp), intent(in), optional :: sample_weight(:)
    real(dp) :: weights(n),mass
    integer :: i
    weights=1
    if(.not.present(sample_weight)) return
    call require(size(sample_weight)==n,'ranking sample weight length mismatch')
    call require(all(ieee_is_finite(sample_weight)),'ranking sample weights must be finite')
    mass=0
    do i=1,n
      call require(abs(sample_weight(i))<=huge(1._dp)/8-mass,'ranking weight mass exceeds working range')
      mass=mass+abs(sample_weight(i))
    end do
    weights=sample_weight
  end function
  subroutine binary_curve(y,scores,fps,tps,thresholds,pos_label,sample_weight)
    integer, intent(in) :: y(:)
    real(dp), intent(in) :: scores(:)
    real(dp), allocatable, intent(out) :: fps(:),tps(:),thresholds(:)
    integer, intent(in), optional :: pos_label
    real(dp), intent(in), optional :: sample_weight(:)
    real(dp), allocatable :: weights(:),filtered(:),fp(:),tp(:),cutoffs(:)
    integer, allocatable :: active(:),order(:)
    real(dp) :: positives,negatives
    integer :: n,i,j,m,pos
    logical :: last
    call check_vectors(y,scores)
    if(.not.present(pos_label)) call require(label_count(y)<=2,'ranking multiclass targets need an explicit positive label')
    weights=sample_weights(size(y),sample_weight)
    active=pack([(i,i=1,size(y))],weights/=0)
    call require(size(active)>0,'ranking needs at least one nonzero-weight sample')
    pos=positive_label(y(active),pos_label); filtered=scores(active); order=stable_order(filtered)
    n=size(active); active=active(order(n:1:-1)); allocate(fp(n),tp(n),cutoffs(n))
    positives=0; negatives=0; m=0
    do i=1,n
      j=active(i)
      if(y(j)==pos) then
        positives=positives+weights(j)
      else
        negatives=negatives+weights(j)
      end if
      last=i==n
      if(i<n) last=scores(j)/=scores(active(i+1))
      if(.not.last) cycle
      m=m+1; tp(m)=positives; fp(m)=negatives
      if(.not.present(sample_weight)) fp(m)=real(i,dp)-positives
      cutoffs(m)=scores(j)
    end do
    fps=fp(:m); tps=tp(:m); thresholds=cutoffs(:m)
  end subroutine
  subroutine roc_curve(y,scores,fpr,tpr,thresholds,pos_label,sample_weight,drop_intermediate)
    integer, intent(in) :: y(:)
    real(dp), intent(in) :: scores(:)
    real(dp), allocatable, intent(out) :: fpr(:),tpr(:),thresholds(:)
    integer, intent(in), optional :: pos_label
    real(dp), intent(in), optional :: sample_weight(:)
    logical, intent(in), optional :: drop_intermediate
    real(dp), allocatable :: fp(:),tp(:),cuts(:)
    logical, allocatable :: keep(:)
    logical :: drop
    integer :: i,n
    call binary_curve(y,scores,fp,tp,cuts,pos_label,sample_weight)
    n=size(fp); drop=.true.; if(present(drop_intermediate)) drop=drop_intermediate
    if(drop.and.n>2) then
      allocate(keep(n)); keep=.true.
      do i=2,n-1
        keep(i)=((fp(i+1)-fp(i))-(fp(i)-fp(i-1)))/=0.or.((tp(i+1)-tp(i))-(tp(i)-tp(i-1)))/=0
      end do
      fp=pack(fp,keep); tp=pack(tp,keep); cuts=pack(cuts,keep)
    end if
    fp=[0._dp,fp]; tp=[0._dp,tp]; thresholds=[ieee_value(1._dp,ieee_positive_inf),cuts]
    n=size(fp); fpr=spread(undefined(),1,n); tpr=fpr
    if(fp(n)>0) fpr=ratio(fp,fp(n))
    if(tp(n)>0) tpr=ratio(tp,tp(n))
  end subroutine
  subroutine precision_recall_curve(y,scores,precision,recall,thresholds,pos_label,sample_weight,drop_intermediate)
    integer, intent(in) :: y(:)
    real(dp), intent(in) :: scores(:)
    real(dp), allocatable, intent(out) :: precision(:),recall(:),thresholds(:)
    integer, intent(in), optional :: pos_label
    real(dp), intent(in), optional :: sample_weight(:)
    logical, intent(in), optional :: drop_intermediate
    real(dp), allocatable :: fp(:),tp(:),cuts(:),p(:),r(:)
    logical, allocatable :: keep(:)
    logical :: drop
    integer :: i,n
    call binary_curve(y,scores,fp,tp,cuts,pos_label,sample_weight)
    n=size(fp); drop=.false.; if(present(drop_intermediate)) drop=drop_intermediate
    if(drop.and.n>2) then
      allocate(keep(n)); keep=.true.
      do i=2,n-1
        keep(i)=tp(i)/=tp(i-1).or.tp(i+1)/=tp(i)
      end do
      fp=pack(fp,keep); tp=pack(tp,keep); cuts=pack(cuts,keep)
    end if
    n=size(fp); allocate(p(n),r(n)); p=0; r=1
    do i=1,n
      if(tp(i)+fp(i)/=0) p(i)=ratio(tp(i),tp(i)+fp(i))
    end do
    if(tp(n)/=0) r=ratio(tp,tp(n))
    precision=[p(n:1:-1),1._dp]; recall=[r(n:1:-1),0._dp]; thresholds=cuts(n:1:-1)
  end subroutine
  integer function insertion(values,key,right_side) result(index)
    real(dp), intent(in) :: values(:),key
    logical, intent(in) :: right_side
    integer :: first,last,middle
    first=1; last=size(values)+1
    do while(first<last)
      middle=first+(last-first)/2
      if(values(middle)<key.or.(right_side.and.values(middle)==key)) then
        first=middle+1
      else
        last=middle
      end if
    end do
    index=first
  end function
  subroutine det_curve(y,scores,fpr,fnr,thresholds,pos_label,sample_weight)
    integer, intent(in) :: y(:)
    real(dp), intent(in) :: scores(:)
    real(dp), allocatable, intent(out) :: fpr(:),fnr(:),thresholds(:)
    integer, intent(in), optional :: pos_label
    real(dp), intent(in), optional :: sample_weight(:)
    real(dp), allocatable :: fp(:),tp(:),cuts(:),fn(:)
    integer :: n,first,last
    call binary_curve(y,scores,fp,tp,cuts,pos_label,sample_weight)
    call require(label_count(y)==2,'DET curve requires exactly two classes')
    n=size(fp); fn=tp(n)-tp; first=insertion(fp,fp(1),.true.)-1; last=insertion(tp,tp(n),.false.)
    fpr=ratio(fp(last:first:-1),fp(n)); fnr=ratio(fn(last:first:-1),tp(n)); thresholds=cuts(last:first:-1)
  end subroutine
  real(dp) function auc(x,y) result(area)
    real(dp), intent(in) :: x(:),y(:)
    real(dp), allocatable :: dx(:),terms(:)
    real(dp) :: direction
    integer :: n
    n=size(x)
    call require(n==size(y).and.n>=2,'AUC requires equal vectors with at least two points')
    call require(all(ieee_is_finite(x)).and.all(ieee_is_finite(y)),'AUC coordinates must be finite')
    dx=x(2:)-x(:n-1); direction=1
    if(any(dx<0)) then
      call require(all(dx<=0),'AUC x coordinates must be monotonic'); direction=-1
    end if
    terms=dx*(y(:n-1)+y(2:))/2; area=direction*pair_sum(terms)
  end function
  real(dp) function roc_auc_score(y,scores,pos_label,sample_weight,max_fpr) result(area)
    integer, intent(in) :: y(:)
    real(dp), intent(in) :: scores(:)
    integer, intent(in), optional :: pos_label
    real(dp), intent(in), optional :: sample_weight(:),max_fpr
    real(dp), allocatable :: fp(:),tp(:),thresholds(:),weights(:)
    real(dp) :: limit,interpolated,minimum
    integer :: pos,stop
    call check_vectors(y,scores)
    limit=1; if(present(max_fpr)) limit=max_fpr
    call require(ieee_is_finite(limit),'max_fpr must be finite')
    call require(limit>0.and.limit<=1,'max_fpr must be in (0,1]')
    call require(label_count(y)<=2,'ROC AUC requires binary targets')
    area=undefined(); if(label_count(y)==1) return
    pos=maxval(y); if(present(pos_label)) pos=pos_label
    call require(any(y==pos),'invalid positive label')
    call roc_curve(y,scores,fp,tp,thresholds,pos,sample_weight)
    if(limit==1) then
      if(any(ieee_is_nan(fp)).or.any(ieee_is_nan(tp))) return
      area=auc(fp,tp); return
    end if
    call require(.not.any(ieee_is_nan(fp)),'partial ROC AUC requires negative-class support')
    stop=insertion(fp,limit,.true.)
    call require(stop>=2,'partial ROC AUC requires negative-class support')
    if(any(ieee_is_nan(fp)).or.any(ieee_is_nan(tp))) return
    interpolated=tp(stop-1)+(tp(stop)-tp(stop-1))*(limit-fp(stop-1))/(fp(stop)-fp(stop-1))
    area=auc([fp(:stop-1),limit],[tp(:stop-1),interpolated])
    minimum=.5_dp*limit**2; area=.5_dp*(1+(area-minimum)/(limit-minimum))
  end function
  real(dp) function average_precision_score(y,scores,pos_label,sample_weight) result(area)
    integer, intent(in) :: y(:)
    real(dp), intent(in) :: scores(:)
    integer, intent(in), optional :: pos_label
    real(dp), intent(in), optional :: sample_weight(:)
    real(dp), allocatable :: precision(:),recall(:),thresholds(:)
    integer :: pos,n
    call check_vectors(y,scores); call require(label_count(y)<=2,'average precision requires binary targets')
    pos=1; if(present(pos_label)) pos=pos_label
    if(label_count(y)==2) call require(any(y==pos),'invalid average precision positive label')
    call precision_recall_curve(y,scores,precision,recall,thresholds,pos,sample_weight)
    n=size(recall); area=-pair_sum((recall(2:)-recall(:n-1))*precision(:n-1))
    if(area<=0) area=0
  end function
  subroutine calibration_curve(y,prob,prob_true,prob_pred,n_bins,strategy,pos_label)
    integer, intent(in) :: y(:)
    real(dp), intent(in) :: prob(:)
    real(dp), allocatable, intent(out) :: prob_true(:),prob_pred(:)
    integer, intent(in), optional :: n_bins,pos_label
    character(*), intent(in), optional :: strategy
    integer, allocatable :: order(:),counts(:),positives(:)
    real(dp), allocatable :: edges(:),sums(:),sorted(:)
    real(dp) :: step,q,index,fraction,difference
    integer :: bins,pos,i,j,left,right
    character(:), allocatable :: selected
    call check_vectors(y,prob); pos=positive_label(y,pos_label)
    call require(label_count(y)<=2,'calibration curve requires binary targets')
    call require(all(prob>=0).and.all(prob<=1),'calibration probabilities must lie in [0,1]')
    bins=5; if(present(n_bins)) bins=n_bins
    call require(bins>0.and.bins<huge(bins),'calibration n_bins must be positive and below native index limit')
    selected='uniform'; if(present(strategy)) selected=trim(strategy)
    call require(selected=='uniform'.or.selected=='quantile','unknown calibration bin strategy')
    allocate(edges(bins+1),sums(bins),counts(bins),positives(bins)); sums=0; counts=0; positives=0
    step=1._dp/bins; edges=[(i*step,i=0,bins)]; edges(bins+1)=1
    if(selected=='quantile') then
      order=stable_order(prob); sorted=prob(order)
      do i=1,bins+1
        q=(edges(i)*100)/100; index=(size(prob)-1)*q; left=floor(index)+1; right=min(size(prob),left+1)
        fraction=index-floor(index); difference=sorted(right)-sorted(left)
        if(fraction<.5_dp) then
          edges(i)=sorted(left)+difference*fraction
        else
          edges(i)=sorted(right)-difference*(1-fraction)
        end if
      end do
    end if
    do i=1,size(y)
      j=insertion(edges(2:bins),prob(i),.false.); counts(j)=counts(j)+1; sums(j)=sums(j)+prob(i)
      if(y(i)==pos) positives(j)=positives(j)+1
    end do
    prob_true=real(pack(positives,counts>0),dp)/real(pack(counts,counts>0),dp)
    prob_pred=pack(sums,counts>0)/real(pack(counts,counts>0),dp)
  end subroutine
  real(dp) function brier_score_loss(y,prob,pos_label,sample_weight) result(loss)
    integer, intent(in) :: y(:)
    real(dp), intent(in) :: prob(:)
    integer, intent(in), optional :: pos_label
    real(dp), intent(in), optional :: sample_weight(:)
    real(dp), allocatable :: weights(:),errors(:)
    real(dp) :: mass
    integer :: pos
    call check_vectors(y,prob); call require(label_count(y)<=2,'Brier loss requires binary targets')
    call require(all(prob>=0).and.all(prob<=1),'Brier probabilities must lie in [0,1]')
    pos=maxval(y)
    if(present(pos_label)) then
      pos=pos_label
    else if(all(y==0.or.y==1).or.all(y==-1.or.y==1)) then
      pos=1
    end if
    weights=sample_weights(size(y),sample_weight); mass=pair_sum(weights)
    call require(mass/=0,'Brier sample weights must have nonzero sum')
    errors=(merge(1._dp,0._dp,y==pos)-prob)**2; loss=ratio(pair_sum(weights*errors),mass)
  end function
end module
