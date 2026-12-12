! Owned native response storage shared by Pipeline and model selection (MIT).
module sklearn_response_storage
 use sklearn_common,only:dp,require,label_index
 use sklearn_probability_storage,only:multioutput_probability
 use sklearn_label_binarization,only:label_set
 implicit none
 private
 public::matrix_prediction,list_metadata,vector_metadata
 type::matrix_prediction
  real(dp),allocatable::values(:,:)
  type(multioutput_probability),allocatable::outputs(:)
  type(label_set),allocatable::classes(:)
  integer,allocatable::array_classes(:)
  logical::vector_response=.false.
 end type
contains
 subroutine list_metadata(labels,kind,first,last,column)
  type(label_set),intent(in)::labels(:)
  integer,intent(out)::kind,first,last,column
  integer::i,j,width,second,item
  logical::rectangular,third
  call require(size(labels)>0,'matrix classifier classes are empty')
  call require(allocated(labels(1)%values),'matrix classifier classes are unallocated')
  width=size(labels(1)%values)
  call require(width>0,'matrix classifier classes are empty')
  rectangular=.true.;third=.false.;first=labels(1)%values(1);second=first
  do i=1,size(labels)
   call require(allocated(labels(i)%values),'matrix classifier classes are unallocated')
   call require(size(labels(i)%values)>0,'matrix classifier classes are empty')
   rectangular=rectangular.and.size(labels(i)%values)==width
   do j=1,size(labels(i)%values)
    item=labels(i)%values(j)
    if(item==first.or.item==second) cycle
    if(second==first) then
     second=item
    else
     third=.true.
    end if
   end do
  end do
  kind=4;column=0;last=labels(size(labels))%values(1)
  if(.not.rectangular) return
  if(width>1) then
   if(.not.third) kind=3 ! type_of_target(classes_) == multilabel-indicator
  else
   kind=1;if(third) kind=2
   do i=1,size(labels)
    if(labels(i)%values(1)==last) then
     column=i;exit
    end if
   end do
  end if
 end subroutine
 subroutine vector_metadata(classes,name,kind,first,last,column)
  integer,allocatable,intent(in)::classes(:)
  character(*),intent(in)::name
  integer,intent(out)::kind,first,last,column
  call require(allocated(classes),'matrix classifier is not fitted')
  call require(size(classes)>0,'matrix classifier classes are empty')
  kind=2;if(size(classes)<=2) kind=1
  first=classes(1);last=classes(size(classes))
  if(name=='average_precision') then
   call require(any(classes==1),'average_precision positive label 1 is absent from fitted classes')
   last=1
  end if
  column=label_index(classes,last)
 end subroutine
end module
